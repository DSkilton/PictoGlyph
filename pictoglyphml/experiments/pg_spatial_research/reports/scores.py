"""Compare completed restoration runs on the same development cohort and seeds."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from ...pg_extended_research.common import verify


def _record(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected a local queue file: {path}')
    record = json.loads(path.read_text(encoding='utf8'))
    if not isinstance(record, dict) or record.get('reserved_test_evaluated') is not False:
        raise ValueError(f'Missing development-only confirmation: {path}')
    return record


def _validate_plan(root, plan):
    path = root / 'cohort.json'
    if path.is_symlink() or not path.is_file():
        raise ValueError('Expected a local cohort.json')
    verify(path, plan['cohort_sha256'])
    cohort = json.loads(path.read_text(encoding='utf8'))
    if set(cohort) != {'train', 'validation'} or plan['counts'] != {k: len(v) for k, v in cohort.items()}:
        raise ValueError('Cohort counts differ from restoration plan')
    for split, rows in cohort.items():
        if not rows or any(row['partition'] != split for row in rows):
            raise ValueError(f'Invalid development partition: {split}')

    seeds = defaultdict(set)
    for job in plan['jobs']:
        model, steps, seed = job['model'], job['steps'], job['seed']
        if (model not in ('cnn', 'grid', 'nca') or type(steps) is not int or steps < 1
                or type(seed) is not int or seed < 0 or job['name'] != f'{model}-steps{steps}-s{seed}'):
            raise ValueError('Invalid restoration job name or settings')
        if seed in seeds[model, steps]:
            raise ValueError(f'Duplicate restoration job: {job["name"]}')
        seeds[model, steps].add(seed)
    if len({frozenset(s) for s in seeds.values()}) != 1:
        raise ValueError('Expected the same nonempty set of seeds for every model')


def _score(result, ratio, masks):
    model, blank = result['model'], result['blank_fill']
    total, ink = model['masked_pixels'], model['target_ink_pixels']
    if (type(total) is not int or type(ink) is not int or total <= 0 or not 0 <= ink <= total
            or (total, ink) != (blank['masked_pixels'], blank['target_ink_pixels'])
            or masks.setdefault(ratio, (total, ink)) != (total, ink)):
        raise ValueError(f'Inconsistent mask or target ink counts at {ratio:g}')
    scores = dict(mae=model['masked_mae'], iou=model['masked_ink_iou'], recall=model['masked_ink_recall'],
                  precision=model['masked_ink_precision'], blank_mae=blank['masked_mae'], all_ink_iou=ink / total)
    for key, value in scores.items():
        if value is None and (key == 'precision' or (not ink and key in ('iou', 'recall'))):
            continue
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f'Invalid {key} at {ratio:g}')
    return scores


def _results(root, plan, job):
    folder = root / job['name']
    if folder.is_symlink() or _record(folder / 'status.json').get('status') != 'COMPLETED':
        raise ValueError(f'Expected completed local job: {folder.name}')
    summary = _record(folder / 'summary.json')
    if (summary.get('status') != 'COMPLETED_DEVELOPMENT' or summary.get('job') != job
            or summary.get('cohort_sha256') != plan['cohort_sha256']
            or any(summary.get(k) != v for k, v in plan['counts'].items())):
        raise ValueError(f'Summary differs from development plan: {folder.name}')
    steps = {1} if job['model'] == 'cnn' else {4, job['steps'], 16}
    keys = {f'{r:g}/steps{s}': (r, s) for r in (0.25, 0.4, 0.6) for s in sorted(steps)}
    if summary['metrics'].keys() != keys.keys():
        raise ValueError(f'Unexpected or missing evaluation settings: {folder.name}')
    for key, (ratio, step) in keys.items():
        yield ratio, step, summary['metrics'][key]


def collect(root: Path) -> tuple[dict, list[dict]]:
    root = root.resolve(strict=True)
    plan = _record(root / 'plan.json')
    groups = defaultdict(list)
    masks = {}
    try:
        _validate_plan(root, plan)
        for job in plan['jobs']:
            for ratio, steps, result in _results(root, plan, job):
                groups[job['model'], job['steps'], ratio, steps].append(_score(result, ratio, masks))
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f'Malformed restoration queue: {exc}') from exc

    rows = []
    for (model, train_steps, ratio, steps), runs in sorted(groups.items()):
        row = dict(model=model, train_steps=train_steps, steps=steps, ratio=ratio, seeds=len(runs))
        for key in runs[0]:
            values = [r[key] for r in runs]
            row[key] = None if None in values else fmean(values)
        rows.append(row)
    return plan, rows
