"""P9. Separate paired transliteration, distributional similarity, and temporal replication."""
from collections import Counter, defaultdict
from math import log, sqrt
from random import Random
from statistics import mean, median
import json


def blocked(reason):
    return dict(status='BLOCKED_DATA', reason=reason)


def write_records(path, rows):
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True), file=handle)


def split(rows):
    if any(r['split'] not in {'train', 'validation'} for r in rows) or len({r['group'] for r in rows}) != len(rows):
        raise ValueError('Expected disjoint development groups')
    return tuple([r for r in rows if r['split'] == side] for side in ('train', 'validation'))


def _pairs(rows):
    for row in rows:
        for a, b, edition in row.get('paired', []):
            for x, y in zip(a, b, strict=True):
                yield x, y, row['group'], edition


def _map(pairs):
    table = defaultdict(Counter)
    for source, target, *_ in pairs:
        table[source][target] += 1
    return {k: sorted(v, key=lambda z: (-v[z], z)) for k, v in table.items()}


def correspondence(rows, output, seed):
    train, val = split(rows)
    examples = list(_pairs(train))
    tests = list(_pairs(val))
    if len({p[2] for p in examples}) < 4 or len({p[2] for p in tests}) < 2:
        return blocked('Need independent editions with matched Greek-script and Latin-script transliteration segments.')
    mapping = _map(examples)
    prior = Counter(p[1] for p in examples).most_common(1)[0][0]
    evidence = defaultdict(set)
    for x, y, _, ref in examples:
        evidence[x, y].add(ref)
    predicted = []
    for x, y, group, ref in tests:
        candidates = mapping.get(x, [])
        predicted.append(dict(edition=ref, group=group, character=x, expected=y,
                              candidates=[dict(letter=c, editions=sorted(evidence[x, c])[:5]) for c in candidates[:3]],
                              rank=candidates.index(y) + 1 if y in candidates else None))
    write_records(output / 'transliterations.jsonl', predicted)
    rng = Random(seed)
    targets = [pair[1] for pair in examples]
    controls = []
    for _ in range(100):
        rng.shuffle(targets)
        table = _map(zip((p[0] for p in examples), targets, strict=True))
        controls.append(mean(table.get(x, [None])[0] == y for x, y, *_ in tests))
    return dict(status='COMPLETE', training_editions=len({p[3] for p in examples}), validation_editions=len({p[3] for p in tests}),
                groups=len({p[2] for p in tests}), positions=len(tests), supported=mean(p[0] in mapping for p in tests),
                top1=mean(p['rank'] == 1 for p in predicted), prior_top1=mean(p[1] == prior for p in tests),
                shuffled_top1=mean(controls), mrr=mean(1 / p['rank'] if p['rank'] else 0 for p in predicted),
                note='Small selected equal-length transliterations. Positional alignment is a proxy. No translation or ancestry claim.')


def _contrast(a, b, signs):
    rates = []
    for side in (a, b):
        total = Counter()
        for row in side:
            counts = Counter(row['tokens'])
            total.update({s: n / len(row['tokens']) for s, n in counts.items()})
        rates.append({s: total[s] / len(side) for s in signs})
    return {s: rates[1][s] - rates[0][s] for s in signs}


def temporal(rows, output, seed):
    train, val = split(rows)
    train, val = ([r for r in side if r['date_min'] is not None and r['date_max'] is not None] for side in (train, val))
    if len({r['date_basis'] for r in train + val}) != 1 or len(train) < 8:
        return blocked('Insufficient comparable dated groups.')
    cut = median((r['date_min'] + r['date_max']) / 2 for r in train)
    a, b, c, d = [side for records in (train, val) for side in
                  ([r for r in records if r['date_max'] < cut], [r for r in records if r['date_min'] > cut])]
    sizes = [len(x) for x in (a, b, c, d)]
    if min(sizes[:2]) < 4 or min(sizes[2:]) < 2:
        return dict(blocked('Too few groups wholly before and after training cutoff.'), cutoff=cut, group_counts=sizes)
    signs = [s for s, n in Counter(s for row in a + b for s in set(row['tokens'])).items() if n >= 5]
    if len(signs) < 2:
        return blocked('Need multiple signs supported by five training groups.')
    train_diff = _contrast(a, b, signs)
    val_diff = _contrast(c, d, signs)
    selected = sorted(signs, key=lambda s: (-abs(train_diff[s]), s))[:10]
    def replicate(diff):
        return mean(train_diff[s] * diff[s] > 0 for s in selected)

    null = []
    pool = c + d
    rng = Random(seed)
    for _ in range(100):
        rng.shuffle(pool)
        null.append(replicate(_contrast(pool[:len(c)], pool[len(c):], selected)))
    rows = [dict(sign=s, training_change=train_diff[s], validation_change=val_diff[s],
                 repeated_direction=train_diff[s] * val_diff[s] > 0) for s in selected]
    write_records(output / 'time-contrasts.jsonl', rows)
    return dict(status='COMPLETE', cutoff=cut, basis=train[0]['date_basis'], group_counts=sizes, signs=len(selected),
                replication=replicate(val_diff), shuffled=mean(null), changes=rows,
                note='Late minus early mean within-group share. Crossing intervals excluded. Differences can reflect changes in sources.')


def _profiles(rows):
    left, right = defaultdict(Counter), defaultdict(Counter)
    groups = Counter()
    for r in rows:
        if not r['ordered']:
            continue
        groups.update(set(r['tokens']))
        for seg in r.get('sequences', [r['tokens']]):
            for i, x in enumerate(seg):
                left[x][seg[i-1] if i else ''] += 1
                right[x][seg[i+1] if i+1 < len(seg) else ''] += 1
    def features(counter, x):
        n = sum(counter.values())
        entropy = -sum(k/n * log(k/n) for k in counter.values()) / log(max(2, len(groups) + 1))
        return (entropy, counter[x]/n)
    return {s: features(left[s], s) + features(right[s], s) for s, n in groups.items() if n >= 5 and sum(left[s].values()) >= 20}


def _distance(x, y):
    return sqrt(sum((a-b)**2 for a, b in zip(x, y, strict=True)))


def parallels(greek, latin, output, seed):
    g, gv = map(_profiles, split(greek))
    l, lv = map(_profiles, split(latin))
    if min(map(len, (g, gv, l, lv))) < 3:
        return blocked('Need ordered, independently supported Greek and Latin training and validation profiles.')
    records = []
    for sign in sorted(g):
        rank = sorted(l, key=lambda t: (_distance(g[sign], l[t]), t))
        best = rank[0]
        eligible = [t for t in rank if t in lv]
        test_rank = None
        if sign in gv and best in lv and len(eligible) > 2:
            check = sorted(eligible, key=lambda t: (_distance(gv[sign], lv[t]), t))
            test_rank = check.index(best) + 1
        records.append(dict(greek=sign, latin=best, distance=_distance(g[sign], l[best]), next_best=rank[1:3],
                            validation_rank=test_rank, validation_pool=len(eligible), greek_features=g[sign], latin_features=l[best]))
    write_records(output / 'structural-parallels.jsonl', records)
    checked = [r for r in records if r['validation_rank']]
    if not checked:
        return blocked('No paired profiles supported in validation.')
    return dict(status='COMPLETE', nominated=len(records), checked=len(checked),
                repeated_top1=mean(r['validation_rank'] == 1 for r in checked),
                random_top1=mean(1/r['validation_pool'] for r in checked),
                note='Left/right neighbour entropy and self-repeat rate, including segment boundaries. Tests stability only. Different editorial conventions confound comparisons.')
