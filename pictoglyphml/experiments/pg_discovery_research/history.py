"""P55. Does historical context help predict the next visible sign in a dated inscription?"""
from collections import Counter, defaultdict

import numpy as np

from ..pg_context_learning import study
from ..pg_context_learning.attribution import _interval, _year
from ..pg_contextual_research.comparisons import write_records
from ..pg_integrated_research.design import fingerprint

SOURCES = {'sicily-greek': ('grc', 'origDate', 'origPlace_modern_locality'),
           'lire': ('Latin', 'inscription_date', 'province_label_clean')}
METHODS = ('previous', 'time', 'place', 'combined', 'shuffled')
METRICS = ('top1', 'top3', 'equal_group_top1')


def _place(row):
    return row['region'].strip().casefold()


def _pairs(row):
    return [(a, b) for line in row['sequences'] for a, b in zip(line, line[1:])]


def _panels(data, name, arm):
    language, dating, locality = SOURCES[name]
    owners = {}
    for row in data[name]:
        if (not row['ordered'] or row['language'] != language or len(row['sequence_ids']) != len(row['sequences'])
                or row['tokens'] != [t for line in row['sequences'] for t in line]):
            raise ValueError('Need verified ordering, language and sequence boundaries')
        for key in row.get('ids', []) + row['sequence_ids']:
            if not key or owners.setdefault(key, row['group']) != row['group']:
                raise ValueError('Empty or shared edition identity')

    def valid(row):
        if not _interval(row) or row['date_basis'] != dating or row['region_basis'] != locality or not _place(row):
            return False
        if name == 'sicily-greek' and _place(row) in {'sicily', 'sicilia', 'malta'}:
            return False
        return any(len(seq) > 1 for seq in row['sequences'])

    return tuple([r for r in rows if valid(r)] for rows in study.cohort(data, name, arm))


def _periods(train):
    cells = defaultdict(list)
    for r in train:
        a, b = [int((year - 1) // 200) for year in _interval(r)]
        if a == b:
            cells[_place(r), a].append(r)
    for (site, period), rows in sorted(cells.items()):
        profile = Counter()
        for row in rows:
            pairs = _pairs(row)
            profile.update({key: count / len(pairs) for key, count in Counter(pairs).items()})
        yield dict(locality=site, date_min=_year(200*period + 1), date_max=_year(200*period + 200),
                   training_groups=[r['group'] for r in rows],
                   transitions=[[a, b, weight/len(rows)] for (a, b), weight in profile.most_common(8)])


def _weights(train, query):
    start = _interval(query)[0]
    lag = np.array([start - _interval(r)[1] for r in train], dtype=np.int64)
    indices = np.flatnonzero(lag > 0)
    recent = np.exp2(-lag[indices] / 150.)
    match = np.array([_place(train[i]) == _place(query) for i in indices], dtype=bool)
    local = 1 + 2 * match
    both = recent * local
    rng = np.random.default_rng(5517)
    values = np.stack([np.ones(len(indices)), recent, local, both, rng.permutation(both)])
    weights = np.zeros((len(METHODS), len(train)))
    if len(indices):
        weights[:, indices] = values / values.mean(1, keepdims=True)
    audit = dict(group=query['group'], locality=query['region'], interval=[query['date_min'], query['date_max']],
                 earlier=len(indices), local=int(match.sum()), closest_lag=int(lag[indices].min()) if len(indices) else None,
                 time_contrast=len(set(lag[indices])) > 1, place_contrast=bool(match.any() and not match.all()))
    return weights, audit


def _hist(train, index):
    profiles = np.zeros((len(train), len(index), len(index)))
    for i, r in enumerate(train):
        pairs = _pairs(r)
        for (a, b), n in Counter(pairs).items():
            profiles[i, index[a], index[b]] = n / len(pairs)
    return profiles.reshape(len(train), -1)


def _predict(weights, profiles, previous, device):
    import torch

    k = int(np.sqrt(profiles.shape[1]))
    design = torch.as_tensor(weights, device=device)
    counts = (design @ profiles).reshape(len(METHODS), k, k)
    marginal = counts.sum(1)
    marginal /= marginal.sum(1, keepdim=True).clamp(min=1)
    conditional = counts + marginal[:, None, :]
    scores = torch.cat([conditional, marginal[:, None, :]], 1)
    votes = scores[:, torch.as_tensor(previous, device=device)].cpu().numpy()
    return dict(zip(METHODS, votes), frequency=np.broadcast_to(marginal[0].cpu().numpy(), votes[0].shape))


def _credit(score, labels, k):
    targets = score[np.arange(len(labels)), labels][:, None]
    ranks = (score > targets).sum(1)
    ties = (score == targets).sum(1)
    return (labels >= 0) * (targets[:, 0] > 0) * np.clip((k - ranks) / ties, 0, 1)


def _study(name, train, val, device, stage):
    import torch

    dataset = name + '-evolution'
    digest = fingerprint([repr((q['group'], q['sequence_ids'], q['sequences'], q['date_min'], q['date_max'], _place(q)))
                          for q in val])
    common = dict(dataset=dataset, eval_sha256=digest, n=sum(len(_pairs(q)) for q in val),
                  train_n=sum(len(_pairs(r)) for r in train))
    methods = (*METHODS, 'frequency')
    write_records(stage / f'{dataset}-periods.jsonl', _periods(train))
    if not train or not val:
        return [dict(common, method=method, metric=metric, value=None, status='BLOCKED_DATA',
                     reason='No eligible dated and placed training or validation transitions')
                for method in methods for metric in METRICS]
    alphabet = sorted({t for r in train for t in r['tokens']})
    index = {t: i for i, t in enumerate(alphabet)}
    profiles = torch.as_tensor(_hist(train, index), device=device)
    results = defaultdict(list)
    audits = []
    for query in val:
        weights, audit = _weights(train, query)
        pairs = _pairs(query)
        previous = np.array([index.get(a, -1) for a, _ in pairs])
        votes = _predict(weights, profiles, previous, device)
        labels = np.array([index.get(b, -1) for _, b in pairs])
        audit.update(n=len(pairs), top1={}, leaders={})
        for method, scores in votes.items():
            first = _credit(scores, labels, 1)
            results[method].append((first, _credit(scores, labels, 3)))
            audit['top1'][method] = float(first.mean())
            if method in ('previous', 'combined'):
                decisions = {}
                for (a, _), row in zip(pairs, scores):
                    if a not in decisions:
                        keys = np.flatnonzero((row > 0) & (row == row.max()))
                        decisions[a] = [alphabet[j] for j in keys]
                audit['leaders'][method] = decisions
        audits.append(audit)
    write_records(stage / f'{dataset}-audit.jsonl', audits)
    support = dict(time=sum(q['time_contrast'] for q in audits), place=sum(q['place_contrast'] for q in audits),
                   combined=sum(q['time_contrast'] and q['place_contrast'] for q in audits))
    support['shuffled'] = support['combined']
    rows = []
    for method, scores in results.items():
        first, third = zip(*scores)
        values = [np.concatenate(first).mean(), np.concatenate(third).mean(), np.mean([x.mean() for x in first])]
        supported = support.get(method, sum(q['earlier'] > 0 for q in audits))
        for metric, value in zip(METRICS, values):
            item = dict(common, method=method, metric=metric, value=float(value))
            if supported < 2:
                item.update(value=None, status='BLOCKED_DATA', reason='Fewer than two informative validation groups')
            rows.append(item)
    return rows


def p55(data, arm, device, stage):
    return [row for name in SOURCES if name in data for row in _study(name, *_panels(data, name, arm), device, stage)]
