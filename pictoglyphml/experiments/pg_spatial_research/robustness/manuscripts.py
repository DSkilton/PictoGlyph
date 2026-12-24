"""Describe validation changes by manuscript, keeping repeated seeds paired."""

from collections import defaultdict
from statistics import fmean


def _index(records):
    settings = defaultdict(lambda: defaultdict(dict))
    controls = {}
    cohort = None
    for row in records:
        key = row.get('shape', 'square'), row['ratio']
        method = row['model'], row['train_steps'], row['steps']
        runs = settings[key][method]
        if row['seed'] in runs:
            raise ValueError('Duplicate restoration seed')
        groups = row['by_group']
        clean = {g: (v['n'], v['clean_top1']) for g, v in groups.items()}
        damaged = {g: v['damaged_top1'] for g, v in groups.items()}
        if not groups or any(v['n'] <= 0 for v in groups.values()) or sum(v['n'] for v in groups.values()) != row['n']:
            raise ValueError('Invalid manuscript counts')
        if cohort is None:
            cohort = clean
        if cohort != clean or controls.setdefault(key, damaged) != damaged:
            raise ValueError('Mismatched manuscript controls')
        runs[row['seed']] = groups
    if not settings or any(len({frozenset(runs) for runs in methods.values()}) != 1 for methods in settings.values()):
        raise ValueError('Expected matched seeds in each damage setting')
    return settings, {g: cohort[g][0] for g in sorted(cohort)}


def _changes(net, n):
    return dict(seeds=len(net), positive_seeds=sum(x > 0 for x in net), negative_seeds=sum(x < 0 for x in net),
                tied_seeds=net.count(0), mean_net_correct=fmean(net), mean_delta_pp=100 * fmean(net) / n,
                min_delta_pp=100 * min(net) / n, max_delta_pp=100 * max(net) / n)


def _contrasts(setting, counts, changes):
    target = changes.get(('nca', 8, 16))
    if target is None:
        return
    total = sum(counts.values())
    for reference in (None, ('cnn', 1, 1), ('nca', 16, 16)):
        if reference and reference not in changes:
            continue
        label = '-'.join(map(str, reference)) if reference else 'damaged'
        paired = target
        if reference:
            control = changes[reference]
            paired = {g: [a - b for a, b in zip(target[g], control[g], strict=True)] for g in counts}
        total_net = sum(map(sum, paired.values()))
        equal = fmean(100 * fmean(paired[g]) / n for g, n in counts.items())
        for group, n in counts.items():
            seeds = len(paired[group])
            rest = total - n
            omitted = 100 * (total_net - sum(paired[group])) / (rest * seeds) if rest else None
            yield dict(**setting, reference=label, group=group, n=n, **_changes(paired[group], n),
                       pooled_delta_pp=100 * total_net / (total * seeds), equal_group_delta_pp=equal,
                       without_group_delta_pp=omitted)


def analyse(records):
    """Compare each method to damaged, then NCA 8→16 to matched controls. One n per manuscript."""
    groups, contrasts = [], []
    settings, counts = _index(records)
    for (shape, ratio), methods in sorted(settings.items()):
        setting = dict(shape=shape, ratio=ratio)
        changes = defaultdict(dict)
        for method, runs in sorted(methods.items()):
            model, train_steps, steps = method
            for group, n in counts.items():
                rows = [runs[seed][group] for seed in sorted(runs)]
                net = [r['fixed'] - r['broken'] for r in rows]
                changes[method][group] = net
                groups.append(dict(**setting, model=model, train_steps=train_steps, steps=steps, group=group, n=n,
                                   clean_top1=rows[0]['clean_top1'], damaged_top1=rows[0]['damaged_top1'],
                                   mean_top1=fmean(r['top1'] for r in rows), mean_fixed=fmean(r['fixed'] for r in rows),
                                   mean_broken=fmean(r['broken'] for r in rows), **_changes(net, n)))
        contrasts.extend(_contrasts(setting, counts, changes))
    return groups, contrasts
