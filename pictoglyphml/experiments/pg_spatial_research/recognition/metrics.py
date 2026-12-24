"""Measure changes in glyph recognition on paired validation examples."""
from collections import defaultdict
from statistics import fmean

import numpy as np


def _hits(ranking, truth):
    if (ranking.ndim != 2 or ranking.shape[0] != len(truth) or not 1 <= ranking.shape[1] <= 5
            or ranking.dtype.kind not in 'iu' or np.any(ranking < 0)):
        raise ValueError('Expected one ranked list of 1 to 5 non-negative class indices per glyph')
    ordered = np.sort(ranking, axis=1)
    if np.any(ordered[:, 1:] == ordered[:, :-1]):
        raise ValueError('A class may appear only once in a ranked list')
    match = ranking == truth[:, None]
    return match[:, 0], float(match.any(axis=1).mean())


def _paired(clean, damaged, restored):
    fixed = int(np.count_nonzero(~damaged & restored))
    broken = int(np.count_nonzero(damaged & ~restored))
    return dict(n=len(clean), clean_top1=float(clean.mean()), damaged_top1=float(damaged.mean()),
                top1=float(restored.mean()), fixed=fixed, broken=broken,
                delta_pp=100 * (fixed - broken) / len(clean))


def measure(truth, groups, clean, damaged, restored):
    """Count unsupported labels (-1) as misses. Top five uses all available columns when k < 5."""
    truth = np.asarray(truth)
    groups = np.asarray(groups, dtype=object)
    if truth.ndim != 1 or not truth.size or truth.dtype.kind not in 'iu' or np.any(truth < -1):
        raise ValueError('Expected non-empty class indices using -1 for unsupported labels')
    if groups.shape != truth.shape or any(not isinstance(g, str) or not g.strip() for g in groups):
        raise ValueError('Expected one non-empty manuscript name per glyph')
    rankings = [np.asarray(r) for r in (clean, damaged, restored)]
    if len({r.shape for r in rankings}) != 1:
        raise ValueError('Rankings must have the same shape')
    (c, c5), (d, d5), (r, r5) = [_hits(ranking, truth) for ranking in rankings]
    by_group = {}
    for group in sorted(set(groups)):
        keep = groups == group
        by_group[str(group)] = _paired(c[keep], d[keep], r[keep])
    return dict(**_paired(c, d, r), top5=r5, clean_top5=c5, damaged_top5=d5,
                supported=int(np.count_nonzero(truth >= 0)), by_group=by_group)


def aggregate(records):
    """Average across matched restoration seeds, retaining the single validation sample size."""
    paired = defaultdict(dict)
    controls = {}
    for row in records:
        key = row['model'], row['train_steps'], row['steps'], row['ratio']
        seed = row['seed']
        if seed in paired[key]:
            raise ValueError(f'Duplicate seed {seed} for {key}')
        clean = (row['n'], row['supported'], row['clean_top1'], row['clean_top5'])
        damaged = (row['damaged_top1'], row['damaged_top5'])
        if controls.setdefault('clean', clean) != clean or controls.setdefault(row['ratio'], damaged) != damaged:
            raise ValueError('Expected identical clean controls and matched damage within each mask ratio')
        paired[key][seed] = row
    if len({frozenset(group) for group in paired.values()}) != 1:
        raise ValueError('Expected a non-empty, matched set of seeds across all conditions')

    summaries = []
    for (model, train_steps, steps, ratio), runs in sorted(paired.items()):
        first = next(iter(runs.values()))
        deltas = [r['delta_pp'] for r in runs.values()]
        summary = dict(model=model, train_steps=train_steps, steps=steps, ratio=ratio, seeds=len(runs),
                       n=first['n'], supported=first['supported'], clean_top1=first['clean_top1'],
                       damaged_top1=first['damaged_top1'], clean_top5=first['clean_top5'], damaged_top5=first['damaged_top5'],
                       min_delta_pp=min(deltas), max_delta_pp=max(deltas), positive_seeds=sum(v > 0 for v in deltas))
        for field in ('top1', 'top5', 'fixed', 'broken', 'delta_pp'):
            summary['mean_' + field] = fmean(r[field] for r in runs.values())
        summaries.append(summary)
    return summaries
