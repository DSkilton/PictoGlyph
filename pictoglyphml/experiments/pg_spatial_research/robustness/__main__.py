"""Run the validation-only restoration follow-up from an existing paired run."""
import argparse
import fcntl
import os
import sys
from pathlib import Path

import numpy as np
import PIL
import torch

from ...pg_extended_research.common import json_write, sha, verify
from ..recognition.__main__ import _device_lock, _progress, _read
from .context import audit
from .experiment import EXTENSION_SEED, Experiment, schedule
from .results import finish, first_pass
from .source import fingerprint, prepare


def _recover(out, jobs, done):
    keys = [f'{i + 1:03d}.json' for i in range(len(done))]
    if len(done) > len(jobs) or set(done) != set(keys) or (out / 'jobs').is_symlink():
        raise ValueError('Unexpected saved job list')
    records = []
    for key, job in zip(keys, jobs):
        path = out / 'jobs' / key
        verify(path, done[key])
        saved = _read(path)
        if (saved['job'] != job or saved.get('reserved_test_evaluated') is not False
                or [r['steps'] for r in saved['records']] != job['steps']):
            raise ValueError(f'Mismatched saved result in {key}')
        records.extend(saved['records'])
    return records


@torch.inference_mode()
def _evaluate(out, inputs, run, jobs, done, limit):
    records = _recover(out, jobs, done)
    if len(done) == len(jobs):
        return records
    pause = out / 'PAUSE'
    device = run['device']
    total = len(jobs)
    _progress(out, 'WAITING' if device == 'cuda' else 'READY', total, done)
    if device == 'cuda':
        print('Waiting for the shared GPU lock')
    with _device_lock(device, inputs[0]['settings'], pause) as ready:
        if not ready or pause.exists():
            return records
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Check CUDA_VISIBLE_DEVICES and the pictoglyph environment.')
        torch.set_num_threads(inputs[0]['settings']['cpu_threads'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        _progress(out, 'RUNNING', total, done)
        print(f"Reading {len(inputs[1]):,} approved validation images on {device}")
        study = Experiment(inputs, run)
        for i, job in enumerate(jobs[len(done):]):
            if pause.exists() or (limit is not None and i >= limit):
                break
            key = f'{len(done) + 1:03d}.json'
            batch = study.run_job(job)
            path = out / 'jobs' / key
            json_write(path, dict(job=job, records=batch, reserved_test_evaluated=False))
            done[key] = sha(path)
            records.extend(batch)
            _progress(out, 'RUNNING', total, done)
            gains = ' '.join(f"{r['steps']}→{r['delta_pp']:+.2f}" for r in batch)
            print(f"[{len(done)}/{total}] {job['name']} {job['shape']} {job['ratio']:.0%}  steps→gain(pp) {gains}", flush=True)
    return records


def _paths(out, source, context, run, plan):
    settings = plan['settings']
    parents = [source, run['queue'], run['classifier'], Path(settings['manifest']).parent, Path(settings['image_root'])]
    if context is not None:
        parents.append(context)
    if any(out.is_relative_to(p.resolve()) or p.resolve().is_relative_to(out) for p in parents):
        raise ValueError('Use a separate output folder outside the source data, models and runs')


def _context_snapshot(root):
    try:
        return audit(root)
    except (OSError, ValueError, TypeError) as exc:
        print(f'Optional context check skipped · {exc}')
        return dict(audit(None), status='UNVERIFIED')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recognition', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--release-sha256')
    p.add_argument('--context-runs', type=Path)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--limit', type=int, help='Pause after this many additional restoration jobs')
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error('Limit must be positive')
    out = args.output.resolve()
    if args.resume:
        prior = _read(out / 'run.json')
        if (out / 'PAUSE').exists():
            p.error('Remove the PAUSE marker before resuming')
        args.recognition = args.recognition or Path(prior['recognition'])
        args.release_sha256 = args.release_sha256 or prior['release_sha256']
        if not args.context_runs and prior['context_runs']:
            args.context_runs = Path(prior['context_runs'])
    elif out.exists():
        p.error('Output exists. Use --resume for an interrupted run.')
    if not args.recognition or not args.release_sha256:
        p.error('New runs require --recognition and --release-sha256')
    root = args.recognition.resolve(strict=True)
    context = args.context_runs.absolute() if args.context_runs else None
    print('Checking original predictions, release, cohort and frozen checkpoints', flush=True)
    inputs, run, previous, anchors, warnings = prepare(root, args.release_sha256)
    _paths(out, root, context, run, inputs[0])
    jobs = list(schedule(inputs[0]))
    identity = fingerprint(root, context, jobs)
    identity.update(release_sha256=args.release_sha256, torch=str(torch.__version__), numpy=np.__version__,
                    pillow=PIL.__version__, device=run['device'], extension_seed=EXTENSION_SEED)
    context_result = prior['context_snapshot'] if args.resume else _context_snapshot(context)
    identity['context_snapshot'] = context_result
    if context and context_result['status'] != 'AUDITED':
        warnings.append('Prior contextual jobs could not be verified. Check the optional context path.')
    if args.resume:
        if identity != prior:
            raise ValueError('Input, code or settings changed since the previous run')
    else:
        out.mkdir(mode=0o700, parents=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            progress = _read(out / 'progress.json')
            done = progress['results_sha256']
            if (progress['total'] != len(jobs) or progress['completed'] != len(done)
                    or progress.get('reserved_test_evaluated') is not False):
                raise ValueError('Inconsistent saved progress')
        else:
            (out / 'jobs').mkdir()
            json_write(out / 'run.json', identity)
            done = {}
            _progress(out, 'READY', len(jobs), done)
        try:
            p1 = first_pass(out, previous, context_result)
            print(f"{len(jobs)} jobs · {sum(len(job['steps']) for job in jobs)} step evaluations · {len(done)} jobs saved")
            records = _evaluate(out, inputs, run, jobs, done, args.limit)
            if len(done) < len(jobs):
                _progress(out, 'PAUSED', len(jobs), done)
                print(f'Paused after {len(done)} jobs. Resume from the same output folder.')
                return 0
            finish(out, records, inputs[1], p1, context_result, anchors, warnings)
            _progress(out, 'COMPLETED', len(jobs), done)
        except BaseException as exc:
            _progress(out, 'INTERRUPTED', len(jobs), done, error=str(exc))
            raise
    return 0


if __name__ == '__main__':
    os.umask(0o077)
    sys.exit(main())
