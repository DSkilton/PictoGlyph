"""Evaluate a frozen classifier on paired clean, damaged and restored validation glyphs."""
import argparse
import csv
import fcntl
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

from ...pg_extended_research.common import json_write, sha, verify
from ..nca import acquire
from .evaluation import Evaluation
from .inputs import load_inputs
from .metrics import aggregate
from .report import render


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected a local file: {path}')
    return json.loads(path.read_text(encoding='utf8'))


def _weight(folder):
    path = folder / 'best.pt'
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected a local checkpoint: {path}')
    return sha(path)


def _cases(plan):
    for ratio in (.4, .25, .6):
        for job in plan['jobs']:
            steps = {1} if job['model'] == 'cnn' else {4, job['steps'], 16}
            for step in sorted(steps):
                yield dict(name=job['name'], model=job['model'], train_steps=job['steps'],
                           steps=step, ratio=ratio, seed=job['seed'])


def _identity(queue, classifier, plan, device):
    settings = plan['settings']
    return dict(queue=queue, classifier=classifier, device=device, torch=str(torch.__version__),
                classifier_sha256=_weight(classifier), classifier_summary=sha(classifier / 'summary.json'),
                release_sha256=settings['release_sha256'], cohort_sha256=plan['cohort_sha256'],
                plan_sha256=sha(queue / 'plan.json'), validation=plan['counts']['validation'],
                weights={j['name']: _weight(queue / j['name']) for j in plan['jobs']},
                summaries={j['name']: sha(queue / j['name'] / 'summary.json') for j in plan['jobs']},
                code={p.name: sha(p) for p in Path(__file__).parent.glob('*.py')},
                mask_seed=8021, update_seed=91723, batch_size=settings['batch_size'],
                preprocessing='1 minus grayscale ink, repeated in RGB channels', reserved_test_evaluated=False)


@contextmanager
def _device_lock(device, settings, pause):
    if device == 'cpu':
        yield True
        return
    print('Waiting for the shared GPU lock', flush=True)
    with Path(settings['gpu_lock']).open('r+') as lock:
        yield acquire(lock, pause)


def _progress(out, state, total, done, **extra):
    json_write(out / 'progress.json', dict(status=state, total=total, completed=len(done),
               reserved_test_evaluated=False, results_sha256=done, **extra))


def _finish(out, records):
    summaries = aggregate(records)
    warnings = [f"{r['name']} at {r['ratio']:g}/steps{r['steps']}" for r in records
                if abs(r['replay']['mae_difference']) > 1e-5]
    examples = [ex for r in records for ex in r['examples']]
    page = render(summaries, examples)
    if warnings:
        warning = f'<p>Check replay differences in summary.json. {len(warnings)} runs differ from saved MAE by over 0.00001.</p>'
        page = page.replace('</header>', '</header>' + warning, 1)
    (out / 'index.html.tmp').write_text(page, encoding='utf8')
    (out / 'index.html.tmp').replace(out / 'index.html')
    with (out / 'summary.csv.tmp').open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (out / 'summary.csv.tmp').replace(out / 'summary.csv')
    json_write(out / 'summary.json', dict(status='COMPLETED_DEVELOPMENT', comparisons=summaries,
               replay_mae_warnings=warnings, reserved_test_evaluated=False, evaluation_count=len(records)))
    print('40% mask · mean restored top-1 and change from damaged input', flush=True)
    for row in sorted(summaries, key=lambda r: -r['mean_delta_pp']):
        if row['ratio'] == .4:
            print(f"{row['model']} {row['train_steps']} -> {row['steps']}   {row['mean_top1']:.2%}   "
                  f"{row['mean_delta_pp']:+.2f} pp   fixed {row['mean_fixed']:.1f}   broken {row['mean_broken']:.1f}")
    if warnings:
        print(f'Check {len(warnings)} replay differences in summary.json')
    print(f'Local review: {out / "index.html"}', flush=True)


@torch.inference_mode()
def _execute(out, inputs, run, cases, done):
    plan, rows, classes, dim = inputs
    settings = plan['settings']
    pause = out / 'PAUSE'
    records = []
    for i, case in enumerate(cases[:len(done)]):
        key = f'{i + 1:03d}.json'
        path = out / 'cases' / key
        verify(path, done[key])
        record = _read(path)
        if any(record[k] != v for k, v in case.items()):
            raise ValueError(f'Different case at {key}')
        records.append(record)
    if len(records) == len(cases):
        return records
    _progress(out, 'WAITING' if run['device'] == 'cuda' else 'RUNNING', len(cases), done)
    with _device_lock(run['device'], settings, pause) as ready:
        if not ready or pause.exists():
            return records
        if run['device'] == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Check CUDA_VISIBLE_DEVICES and the active environment.')
        torch.set_num_threads(settings['cpu_threads'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        _progress(out, 'RUNNING', len(cases), done)
        print(f"Classifying {len(rows):,} clean validation images on {run['device']}", flush=True)
        evaluation = Evaluation(rows, classes, dim, settings, run)
        for case in cases[len(done):]:
            if pause.exists():
                break
            key = f'{len(records) + 1:03d}.json'
            setting = f"{case['ratio']:g}/steps{case['steps']}"
            saved = _read(run['queue'] / case['name'] / 'summary.json')['metrics'][setting]['model']
            record = evaluation.evaluate(case, saved)
            path = out / 'cases' / key
            json_write(path, record)
            done[key] = sha(path)
            records.append(record)
            _progress(out, 'RUNNING', len(cases), done)
            print(f"[{len(done)}/{len(cases)}] {case['name']} {setting}  top1={record['top1']:.2%}  "
                  f"delta={record['delta_pp']:+.2f} pp  fixed={record['fixed']}  broken={record['broken']}", flush=True)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('nca', 'classifier', 'output'):
        parser.add_argument('--' + name, type=Path, required=name == 'output')
    parser.add_argument('--device', choices=['cpu', 'cuda'], help='Defaults to CUDA for new runs')
    parser.add_argument('--release-sha256', help='Expected approved release digest')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if args.resume:
        saved = _read(out / 'run.json')
        args.nca = args.nca or Path(saved['queue'])
        args.classifier = args.classifier or Path(saved['classifier'])
        args.device = args.device or saved['device']
        args.release_sha256 = args.release_sha256 or saved['release_sha256']
        if (out / 'PAUSE').exists():
            parser.error('The PAUSE file is still present. Remove it when ready to resume.')
    elif args.nca is None or args.classifier is None:
        parser.error('--nca and --classifier are required for new runs')
    args.device = args.device or 'cuda'
    queue, classifier = args.nca.resolve(), args.classifier.resolve()
    settings = _read(queue / 'plan.json')['settings']
    if args.release_sha256 and settings['release_sha256'] != args.release_sha256:
        raise ValueError('Unexpected release SHA-256')
    parents = (queue, classifier, Path(settings['manifest']).resolve().parent, Path(settings['image_root']).resolve())
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in parents):
        raise ValueError('Use a separate output directory outside all inputs')
    if not args.resume and out.exists():
        raise FileExistsError(f'Output already exists: {out}. Use --resume to continue a matching run.')
    print('Checking the release, classifier and restoration cohorts', flush=True)
    inputs = load_inputs(queue, classifier)
    run = _identity(queue, classifier, inputs[0], args.device)
    cases = list(_cases(inputs[0]))
    print(f"Planned {len(cases)} paired comparisons using {len(run['weights'])} restoration checkpoints", flush=True)
    if not args.resume:
        out.mkdir(mode=0o700, parents=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = {}
        if args.resume:
            if _read(out / 'run.json') != json.loads(json.dumps(run, default=str)):
                raise ValueError('Checkpoint, cohort, code or execution settings changed. Use a new output directory.')
            progress = _read(out / 'progress.json')
            done = progress['results_sha256']
            keys = {f'{i + 1:03d}.json' for i in range(len(done))}
            if (progress['total'] != len(cases) or progress['completed'] != len(done)
                    or set(done) != keys or len(done) > len(cases)):
                raise ValueError('Inconsistent progress record')
        else:
            (out / 'cases').mkdir()
            json_write(out / 'run.json', run)
            _progress(out, 'READY', len(cases), done)
        try:
            records = _execute(out, inputs, run, cases, done)
            if len(records) != len(cases):
                _progress(out, 'PAUSED', len(cases), done)
                print('Paused. Remove PAUSE and use --resume to continue.')
                return 0
            _finish(out, records)
            _progress(out, 'COMPLETED', len(cases), done)
        except BaseException as exc:
            _progress(out, 'INTERRUPTED', len(cases), done, error=str(exc))
            raise
    return 0


if __name__ == '__main__':
    sys.exit(main())
