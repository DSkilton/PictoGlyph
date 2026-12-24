"""Compare the same masked windows with known, absent and shuffled metadata."""
from collections import Counter, defaultdict
from functools import lru_cache
from random import Random
from statistics import mean

from .comparisons import blocked, split
from .sequence import _segments, _windows


def _fields(row):
    values = [(k, row[k]) for k in ('region', 'material') if row.get(k)]
    if row['date_min'] is not None and row['date_min'] // 200 == row['date_max'] // 200:
        values.append(('period', row['date_min'] // 200))
    return tuple(values)


def _predictor(train, profiles):
    basic, given = defaultdict(Counter), defaultdict(Counter)
    vocab = Counter(t for r in train for t in r['tokens'])
    for pair, sign, pos in _windows(train, 'missing'):
        basic[pair][sign] += 1
        for field in profiles[pos[0]['group']]:
            given[pair, field][sign] += 1
    total = vocab.total()

    @lru_cache(maxsize=16384)
    def predict(pair, fields):
        counts = basic.get(pair, {})
        mass = (sum(counts.values()) + 5) * total
        prior = {s: (counts.get(s, 0) * total + 5 * n) / mass for s, n in vocab.items()}
        adjusted = prior.copy()
        active = 0
        for field in fields:
            evidence = given.get((pair, field))
            if evidence:
                active += 1
                mass = evidence.total()
                for s, p in prior.items():
                    adjusted[s] += (evidence[s] + 10 * p) / (mass + 10)
        top = min(adjusted, key=lambda s: (-adjusted[s], s))
        return top, active > 0
    return predict


def evaluate(rows, seed):
    train, val = split([r for r in rows if r['ordered']])
    profiles = [_fields(r) for r in train]
    if len(set(profiles)) < 2 or not any(_fields(r) for r in val) or not any(r['tokens'] for r in train):
        return blocked('Need varying recorded training metadata and validation context.')
    controls = {}
    seen = {tuple(seg) for _, _, seg in _segments(train)}
    novel = {(row['group'], i) for row, i, seq in _segments(val) if tuple(seq) not in seen}
    for experiment in ('known', 'region', 'period', 'material', 'shuffled'):
        if experiment == 'shuffled':
            Random(seed).shuffle(profiles)
        predict = _predictor(train, {r['group']: f for r, f in zip(train, profiles, strict=True)})
        groups = defaultdict(list)
        fresh = []
        active = 0
        for pair, truth, (row, segment, _) in _windows(val, 'missing'):
            fields = _fields(row)
            if experiment not in ('known', 'shuffled'):
                fields = tuple(f for f in fields if f[0] == experiment)
            result, used = predict(pair, fields)
            baseline, _ = predict(pair, ())
            groups[row['group']].append((result == truth, baseline == truth))
            if (row['group'], segment) in novel:
                fresh.append((result == truth, baseline == truth))
            active += used
        predict.cache_clear()
        n = sum(map(len, groups.values()))
        if not n:
            return blocked('No eligible validation positions.')
        hits = sum(x for values in groups.values() for x, _ in values)
        prior = sum(y for values in groups.values() for _, y in values)
        gains = [mean(x-y for x, y in values) for values in groups.values()]
        interval = None
        if len(groups) >= 5:
            rng = Random(seed)
            sample = sorted(sum(rng.choices(gains, k=len(gains))) / len(gains) for _ in range(1000))
            interval = [sample[24], sample[974]]
        controls[experiment] = dict(top1=hits / n, coverage=active / n, gained_positions=hits-prior,
                                    mean_group_gain=mean(gains), group_gain_bootstrap_95pct=interval,
                                    unseen_top1=mean(x for x, _ in fresh) if fresh else None)
    return dict(status='COMPLETE', positions=n, groups=len(groups), absent_top1=prior / n, **controls,
                unseen_positions=len(fresh), unseen_absent_top1=mean(y for _, y in fresh) if fresh else None,
                note='Known place, material and full-interval 200-year bin, each backed off to the two-neighbour distribution. Shuffle whole training profiles. Separate from blind attribution.')
