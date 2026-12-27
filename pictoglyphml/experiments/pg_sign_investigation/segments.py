"""P61. Compare repeated sign strings across independent parent objects."""
from collections import Counter
from math import log2
from random import Random
from statistics import fmean

import numpy as np

from ..pg_discovery_research.order import _check
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from .robust import _paired

WIDTHS = range(2, 9)
LIMIT = 24
DRAWS = 19
METHODS = ('ngram', 'cohesion', 'compression', 'consensus')


def _runs(rows, rng=None):
    for row in rows:
        runs = []
        for seq in row['sequences']:
            signs = list(seq)
            if rng is not None:
                rng.shuffle(signs)
            runs.append(tuple(signs))
        yield row['group'], runs


def _candidates(groups):
    selected = {}
    for width in WIDTHS:
        objects, count, disjoint = Counter(), Counter(), Counter()
        left, right = Counter(), Counter()
        examples = {}
        for group, runs in groups:
            seen = set()
            for j, seq in enumerate(runs):
                end = {}
                for i in range(len(seq) - width + 1):
                    unit = seq[i:i + width]
                    seen.add(unit)
                    count[unit] += 1
                    if i >= end.get(unit, 0):
                        end[unit] = i + width
                        disjoint[unit] += 1
                    if count[unit] == 1:
                        examples[unit] = [group, j, i]
            objects.update(seen)
        frequent = [u for u in count if objects[u] >= 2]
        if not frequent:
            break
        total = count.total()
        for unit, n in count.items():
            for cut in range(1, width):
                left[unit[:cut]] += n
                right[unit[cut:]] += n
        scores = {}
        for unit in frequent:
            weakest = max(left[unit[:k]] * right[unit[k:]] for k in range(1, width))
            scores[unit] = dict(ngram=objects[unit], cohesion=log2(count[unit] * total / weakest),
                                compression=(width - 1) * disjoint[unit] - width - 1)
        for method in METHODS[:-1]:
            ranked = sorted(frequent, key=lambda u: (scores[u][method], objects[u], count[u]), reverse=True)
            for rank, unit in enumerate(ranked[:LIMIT], 1):
                if scores[unit][method] <= 0:
                    break
                item = selected.setdefault(unit, dict(signs=list(unit), train_groups=objects[unit], occurrences=count[unit],
                                                       nonoverlapping=disjoint[unit], example=examples[unit],
                                                       scores=scores[unit], ranks={}))
                item['ranks'][method] = rank
    for item in selected.values():
        item['consensus'] = len(item['ranks']) >= 2
    return selected


def _evaluate(candidates, held):
    by_group = {}
    for item in candidates.values():
        item.update(validation_groups=0, validation_occurrences=0)
    for group, runs in held:
        covered = Counter()
        seen = set()
        for j, seq in enumerate(runs):
            masks = {method: bytearray(len(seq)) for method in METHODS}
            for width in WIDTHS:
                for i in range(len(seq) - width + 1):
                    unit = seq[i:i + width]
                    if unit not in candidates:
                        continue
                    seen.add(unit)
                    item = candidates[unit]
                    item['validation_occurrences'] += 1
                    item.setdefault('validation_example', [group, j, i])
                    for method in item['ranks']:
                        masks[method][i:i + width] = b'\x01' * width
                    if item['consensus']:
                        masks['consensus'][i:i + width] = b'\x01' * width
            covered.update({method: sum(mask) for method, mask in masks.items()})
        for unit in seen:
            candidates[unit]['validation_groups'] += 1
        by_group[group] = dict(signs=sum(map(len, runs)), covered=covered)
    results = {}
    for method in METHODS:
        values = [row['covered'][method] / row['signs'] for row in by_group.values()]
        results[method] = dict(equal_group_coverage=fmean(values), group_hit_rate=fmean(x > 0 for x in values))
    return results, by_group


def p61(name, train, val, device, stage):
    _check(name, train, val)
    if any(not row['tokens'] or not all(row['sequences']) for row in train + val):
        raise ValueError('Require nonempty signs and runs')
    held = list(_runs(val))
    key = dict(dataset=name + '-segments', n=len(val), train_n=len(train), eval_sha256=fingerprint(map(repr, held)))
    path = stage / f'{name}-segments.json'
    if sum(any(len(s) >= 2 for s in r['sequences']) for r in train) < 2 or not any(len(s) >= 2 for _, g in held for s in g):
        reason = 'Need at least two training objects and one validation object with adjacent signs'
        json_write(path, dict(**key, reason=reason))
        return [dict(key, status='BLOCKED_DATA', reason=reason, method=m, value=None, metric='equal_group_coverage')
                for m in (*METHODS, 'shuffled')]
    candidates = _candidates(list(_runs(train)))
    scores, by_group = _evaluate(candidates, held)
    rng = Random(6101)
    draws = []
    null_counts = Counter()
    for _ in range(DRAWS):
        null = _candidates(list(_runs(train, rng)))
        result, controls = _evaluate(null, held)
        null_counts.update({g: r['covered']['consensus'] for g, r in controls.items()})
        draws.append(result)
    for group, record in by_group.items():
        record['covered']['shuffled'] = null_counts[group] / DRAWS
    values = {m: np.array([r['covered'][m] / r['signs'] for r in by_group.values()]) for m in ('consensus', 'shuffled')}
    paired = _paired(list(by_group), values, 'consensus')
    for method in METHODS:
        control = 'shuffled' if method == 'consensus' else method + '_shuffled'
        scores[control] = {metric: fmean(draw[method][metric] for draw in draws) for metric in scores[method]}
    json_write(path, dict(**key, widths=list(WIDTHS), limit_per_width=LIMIT, candidates=list(candidates.values()),
                          by_group=by_group, scores=scores, shuffled_draws=draws, paired_equal_group_coverage=paired))
    return [dict(key, method=method, metric=metric, value=value)
            for method, results in scores.items() for metric, value in results.items()]
