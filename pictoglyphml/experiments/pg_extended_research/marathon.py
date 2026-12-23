from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from .common import json_write, load_release, sha

MODULE = 'pictoglyphml.experiments.pg_extended_research'
SEEDS = (17, 42, 73)


def arms():
    runs = []
    for seed in SEEDS:
        runs.append((f'full-adamw-s{seed}', ['--seed', str(seed)] + (['--export-embeddings'] if seed == 17 else [])))
    for seed in SEEDS:
        runs.append((f'full-adamw-low-decay-s{seed}', ['--seed', str(seed), '--weight-decay', '0.0001']))
    for seed in SEEDS:
        runs.append((f'full-adam-no-decay-s{seed}', ['--seed', str(seed), '--optimiser', 'adam', '--weight-decay', '0']))
    for name in ('masked', 'denoise', 'contrastive'):
        for seed in (17, 42):
            runs.append((f'full-ssl-{name}-s{seed}', ['--seed', str(seed), '--pretrain', name]))
    runs.extend([
        ('full-prune-s17', ['--prune-fraction', '.3']),
        ('full-gan-s17', ['--allow-synthetic', '--synthetic-fraction', '.25']),
        ('full-size64-s17', ['--size', '64']),
        ('full-size128-s17', ['--size', '128']),
        ('full-dim64-s17', ['--embedding-dim', '64']),
        ('full-dim256-s17', ['--embedding-dim', '256']),
        ('curve-25000-train-s17', ['--max-train', '25000']),
        ('curve-100000-train-s17', ['--max-train', '100000']),
    ])
    return runs


def plan(args):
    output = args.output.resolve()
    if output.is_relative_to(args.manifest.resolve().parent):
        raise ValueError('Output must be outside the approved release.')
    if not args.image_root.is_dir() or not args.gpu_lock.is_file():
        raise ValueError('Image root and existing shared GPU lock must exist.')
    rows = load_release(args.manifest, args.release_sha256)
    counts = dict(Counter(r['partition'] for r in rows))
    output.mkdir(parents=True, exist_ok=False)
    common = ['--manifest', str(args.manifest.resolve()), '--release-sha256', args.release_sha256,
              '--image-root', str(args.image_root.resolve()), '--gpu-lock', str(args.gpu_lock.resolve()),
              '--cpu-threads', str(args.cpu_threads), '--workers', str(args.workers), '--batch-size', str(args.batch_size),
              '--epochs', str(args.epochs), '--patience', '5', '--lr', '0.001', '--pause-file', str(output / 'PAUSE')]
    jobs = [{'name': name, 'args': common + ['--output', str(output / name)] + extra}
            for name, extra in arms()]
    payload = {'jobs': jobs, 'release_sha256': args.release_sha256, 'partitions': counts,
               'labelled_train': sum(r['partition'] == 'train' and bool(r['label']) for r in rows),
               'library_stage': {'status': 'BLOCKED_DATA', 'reason': 'Requires a separately approved, deduplicated and protected-overlap-audited library training manifest.'},
               'reserved_test_evaluated': False}
    json_write(output / 'plan.json', payload)
    print(json.dumps({k: v for k, v in payload.items() if k != 'jobs'}, indent=2), flush=True)
    print(f'{len(jobs)} jobs planned; no training started.', flush=True)


def status_of(output, name):
    path = output / name
    if not path.exists():
        return 'PENDING'
    status = path / 'status.json'
    if not status.is_file():
        return 'INCOMPLETE'
    value = json.loads(status.read_text())['status']
    if value == 'COMPLETED':
        summary = path / 'summary.json'
        if not summary.is_file():
            return 'INCOMPLETE'
        result = json.loads(summary.read_text())
        if result.get('status') != 'COMPLETED_DEVELOPMENT' or result.get('reserved_test_evaluated') is not False:
            return 'INCOMPLETE'
    return value


def status(output):
    plan = json.loads((output / 'plan.json').read_text())
    rows = [{'name': job['name'], 'status': status_of(output, job['name'])} for job in plan['jobs']]
    counts = dict(Counter(job['status'] for job in rows))
    return {'counts': counts, 'jobs': rows, 'library_stage': plan['library_stage'],
            'pause_requested': (output / 'PAUSE').exists(), 'reserved_test_evaluated': False}


def run(args):
    output = args.output.resolve()
    payload = json.loads((output / 'plan.json').read_text())
    with (output / '.queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        count = 0
        for job in payload['jobs']:
            if (output / 'PAUSE').exists() or (args.limit is not None and count >= args.limit):
                break
            name = job['name']
            current = status_of(output, name)
            if current == 'COMPLETED':
                continue
            if current not in ('PENDING', 'PAUSED'):
                raise RuntimeError(f'{name}: {current}. Inspect output; queue will not overwrite or silently skip incomplete work.')
            cmd = [sys.executable, '-B', '-u', '-m', MODULE, 'vision', *job['args'], '--device', args.device]
            if current == 'PAUSED':
                cmd.append('--resume')
            print(f'{name}: {"resuming" if current == "PAUSED" else "starting"}', flush=True)
            with (output / f'{name}.log').open('a') as log:
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            count += 1
            updated = status_of(output, name)
            json_write(output / 'progress.json', status(output))
            print(f'{name}: {updated}', flush=True)
            if result.returncode or updated not in ('COMPLETED', 'PAUSED'):
                raise RuntimeError(f'{name} stopped. Inspect {name}.log.')
            if updated == 'PAUSED':
                break
        print(json.dumps(status(output)['counts'], indent=2), flush=True)
        print('Large library stage remains blocked pending an approved manifest.', flush=True)


def analyses(args):
    root = args.output.resolve()
    job = root / 'full-adamw-s17'
    if status_of(root, job.name) != 'COMPLETED':
        raise ValueError('Wait for the first full baseline to complete.')
    plan = json.loads((root / 'plan.json').read_text())
    common = plan['jobs'][0]['args']
    def get(flag):
        return common[common.index(flag) + 1]
    emb = job / 'embeddings'
    profile = json.loads((emb / 'profile.json').read_text())
    if sha(job / 'best.pt') != profile['checkpoint_sha256']:
        raise ValueError('Embedding checkpoint mismatch.')
    base = ['--manifest', get('--manifest'), '--release-sha256', plan['release_sha256'],
            '--vectors', str(emb / 'vectors.npy'), '--vectors-sha256', profile['vectors_sha256'],
            '--vector-index', str(emb / 'index.csv'), '--vector-index-sha256', profile['index_sha256'],
            '--cache-key', 'id', '--manifest-key', 'id', '--profile', json.dumps(profile),
            '--max-train', '10000', '--max-validation', '2000', '--cpu-threads', str(args.cpu_threads)]
    destination = root / 'baseline-analysis'
    destination.mkdir(exist_ok=True)
    with (destination / '.queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, extra in [('probe', []), ('compress', []), ('geometry', ['--dimensions', '64,32', '--clusters', '8,32,64']),
                            ('visualise', [])]:
            out = destination / name
            if out.exists():
                if json.loads((out / 'status.json').read_text())['status'] == 'COMPLETED':
                    continue
                raise RuntimeError(f'Incomplete analysis {out}; inspect without overwriting.')
            print(f'Analysis: {name}', flush=True)
            subprocess.run([sys.executable, '-B', '-u', '-m', MODULE, name, *base, '--output', str(out), *extra], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Serial, pause-aware full development research queue')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--release-sha256', required=True)
    p.add_argument('--image-root', type=Path, required=True)
    p.add_argument('--gpu-lock', type=Path, required=True)
    p.add_argument('--cpu-threads', type=int, default=6)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=20)
    p = sub.add_parser('run')
    p.add_argument('--device', default='cuda')
    p.add_argument('--limit', type=int)
    sub.add_parser('status')
    p = sub.add_parser('analyse')
    p.add_argument('--cpu-threads', type=int, default=4)
    for p in sub.choices.values():
        p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'plan':
        if min(args.cpu_threads, args.epochs) < 1 or args.workers < 0 or args.batch_size < 2:
            parser.error('Invalid execution bounds.')
        plan(args)
    elif args.command == 'run':
        if args.limit is not None and args.limit < 1:
            parser.error('Limit must be positive.')
        run(args)
    elif args.command == 'analyse':
        if args.cpu_threads < 1:
            parser.error('CPU threads must be positive.')
        analyses(args)
    else:
        print(json.dumps(status(args.output.resolve()), indent=2))


if __name__ == '__main__':
    main()
