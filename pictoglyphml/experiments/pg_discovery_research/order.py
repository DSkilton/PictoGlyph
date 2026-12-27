"""P51 and P52. Hold boundaries fixed, then learn a partition from training context."""
from collections import Counter
from itertools import chain
import re

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from sklearn.metrics import adjusted_rand_score

from ..pg_context_learning.study import cohort
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_symbol_research import blind


WINDOW = 4
MAX_TYPES = 2048
MAX_K = 32


def _check(name, train, val):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
        raise ValueError('Require a source slug')
    groups = set()
    for side, rows in [('train', train), ('validation', val)]:
        for r in rows:
            if r['split'] != side or not r['group'] or r['group'] in groups:
                raise ValueError('Expected distinct development groups')
            if not r.get('ordered') or list(chain.from_iterable(r['sequences'])) != r['tokens']:
                raise ValueError('Require ordered streams with intact boundaries')
            groups.add(r['group'])


def _windows(seq):
    return [seq[i:i+WINDOW] for i in range(0, len(seq)-WINDOW+1, WINDOW)]


def _runs(rows, windowed=False):
    return [[s for seq in row['sequences'] for s in (_windows(seq) if windowed else [seq]) if len(s)] for row in rows]


def _cases(rows, windowed=False):
    return [(row['group'], j, i, seq[i-1], seq[i+1], seq[i]) for row in rows
            for j, seq in enumerate(row['sequences']) for i in range(1, len(seq)-1)
            if not windowed or (0 < i % WINDOW < WINDOW - 1 and i // WINDOW < len(seq) // WINDOW)]


def _inventory(runs):
    return {x: i for i, x in enumerate(dict.fromkeys(chain.from_iterable(runs)))}


def _encode(ids, runs):
    return blind._flatten([[ids[x] for x in s] for s in runs])


def _edges(tokens, runs, device):
    import torch
    n = int(tokens.max()) + 1
    freq = np.bincount(tokens)
    pairs = (tokens[:-1] * n + tokens[1:])[runs[:-1] == runs[1:]]
    matrix = np.bincount(pairs, minlength=n*n).reshape(n, n)
    return torch.as_tensor(freq / freq.sum(), device=device), torch.as_tensor(matrix, device=device, dtype=torch.float64)


def _fit(edges):
    import torch
    prior, matrix = edges

    def conditional(x):
        return (x + prior) / (x.sum(1, keepdim=True) + 1)

    left, right = conditional(matrix.T), conditional(matrix)
    return prior, left, right, torch.cat((left.sqrt(), right.sqrt()), dim=1)


def _predict(fit, left, right):
    import torch
    prior, backward, forward, _ = fit
    a = torch.where((left >= 0)[:, None], forward[left], prior)
    b = torch.where((right >= 0)[:, None], backward[right], prior)
    return a * b / prior


def _credit(ids, cases, fit, partition=None):
    import torch
    prior = fit[0]
    labels = np.arange(len(ids)) if partition is None else partition
    tokens = torch.as_tensor(labels, device=prior.device)
    lookup = torch.cat((tokens, tokens.new_tensor([-1])))
    query = torch.tensor([[ids.get(t, -1) for t in c[-3:]] for c in cases], device=prior.device)
    weight = 1.0 if partition is None else fit[4]
    out = []
    for batch in query.split(2048):
        l, r = lookup[batch[:, :2]].T
        score = _predict(fit[:4], l, r)[:, tokens] * weight
        truth = batch[:, 2]
        answer = score.gather(1, truth.clamp_min(0)[:, None])
        better = (score > answer + 1e-12).sum(1)
        ties = ((score - answer).abs() <= 1e-12).sum(1)
        credit = torch.stack([((q - better).double() / ties).clamp(0, 1) for q in (1, 3)])
        out.append((credit * (truth >= 0)).cpu().numpy())
    return np.concatenate(out, axis=1)


def _key(name, train, cases):
    return dict(dataset=name, n=len(cases), eval_sha256=fingerprint(map(repr, cases)), train_n=len(train))


def _blocked(key, methods, reason):
    return [dict(key, method=m, metric='top1', status='BLOCKED_DATA', reason=reason, value=None) for m in methods]


def _score(key, cases, methods, audit):
    groups, index = np.unique([c[0] for c in cases], return_inverse=True)
    index = index.ravel()
    rows = []
    audit['query_groups'] = list(groups)
    audit['scores'] = {}
    for method, (first, third) in methods.items():
        by_group = np.bincount(index, weights=first) / np.bincount(index)
        audit['scores'][method] = dict(top1_sum=float(first.sum()), group_top1=by_group.tolist())
        for metric, values in [('top1', first), ('top3', third), ('equal_group_top1', by_group)]:
            rows.append(dict(key, metric=metric, method=method, value=float(np.mean(values))))
    return rows


def _coverage(rows):
    seqs = list(chain.from_iterable(_runs(rows)))
    return dict(groups=len(rows), lengths=dict(Counter(map(len, seqs))), signs=sum(map(len, seqs)),
                complete_windows=sum(len(s)//WINDOW for s in seqs), discarded_signs=sum(len(s)%WINDOW for s in seqs),
                native_queries=sum(max(len(s)-2, 0) for s in seqs),
                groups_with_windows=sum(any(len(s) >= WINDOW for s in r['sequences']) for r in rows))


def _partition_score(fit, ids, signs, reference):
    profiles = fit[3]
    labels = blind._group((*fit[:3], (profiles @ profiles.T / 2).cpu().numpy()))
    return float(adjusted_rand_score(reference, [int(labels[ids[t]]) for t in signs]))


def _window_panel(name, train, val, device, stage, known):
    runs = list(chain.from_iterable(_runs(train, True)))
    ids = _inventory(runs)
    cases = _cases(val, True)
    key = _key(name+'-window4', train, cases)
    audit = dict(window=WINDOW, train=_coverage(train), validation=_coverage(val), **key)
    path = stage / (name+'-windows.json')
    if not cases or not 2 <= len(ids) <= MAX_TYPES:
        reason = f'Need complete four-sign windows in both splits and 2–{MAX_TYPES} retained training signs'
        json_write(path, dict(audit, reason=reason))
        return _blocked(key, ['context', 'shuffled', 'global_shuffle', 'frequency'], reason)
    flat, boundaries = _encode(ids, runs)
    fit = _fit(_edges(flat, boundaries, device))
    audit.update(train_types=len(ids), unseen_targets=sum(c[-1] not in ids for c in cases))
    scores = {'context': _credit(ids, cases, fit)}
    prior = fit[0]
    const = prior.expand(len(prior), -1)
    scores['frequency'] = _credit(ids, cases, (prior, const, const, None))
    native = list(chain.from_iterable(_runs(train)))
    retained = [s[:len(s)//WINDOW*WINDOW] for s in native if len(s) >= WINDOW]
    scores['same_signs_native_links'] = _credit(ids, cases, _fit(_edges(*_encode(ids, retained), device)))
    native_ids = _inventory(native)
    if len(native_ids) <= MAX_TYPES:
        scores['native'] = _credit(native_ids, cases, _fit(_edges(*_encode(native_ids, native), device)))
    signs = []
    if known:
        vowels, consonants = blind._letters(name)
        signs = sorted(set(chain.from_iterable(r['tokens'] for r in val)).intersection(vowels + consonants))
        if not set(signs) <= ids.keys() or min(len(set(signs).intersection(t)) for t in (vowels, consonants)) < 2:
            signs = []
            audit['partition_unavailable'] = 'Incomplete scoring alphabet in retained windows'
    rows = []
    if signs:
        reference = [s in vowels for s in signs]
        pkey = dict(key, metric='adjusted_rand', n=len(signs), eval_sha256=fingerprint(signs))
        value = _partition_score(fit, ids, signs, reference)
        rows.append(dict(pkey, method='context', value=value))
        audit['partition'] = dict(signs=signs, adjusted_rand=value)
    repeats = 19
    for seed, method in enumerate(['shuffled', 'global_shuffle'], 5101):
        rng = np.random.default_rng(seed)
        controls, ari = [], []
        for j in range(99 if signs else repeats):
            if method == 'shuffled':
                shuffled = rng.permuted(flat.reshape(-1, WINDOW), axis=1).ravel()
            else:
                shuffled = rng.permutation(flat)
            control = _fit(_edges(shuffled, boundaries, device))
            if j < repeats:
                controls.append(_credit(ids, cases, control))
            if signs:
                ari.append(_partition_score(control, ids, signs, reference))
        scores[method] = np.mean(controls, axis=0)
        audit[method] = dict(top1_draws=[float(c[0].mean()) for c in controls])
        if signs:
            rows.append(dict(pkey, method=method, value=float(np.mean(ari))))
            audit[method].update(adjusted_rand_draws=ari, exact=ari.count(1.0))
    rows.extend(_score(key, cases, scores, audit))
    json_write(path, audit)
    return rows


def _cuts(fit, maximum):
    x = fit[3].cpu().numpy()
    if maximum == 1:
        return np.zeros((len(x), 1), dtype=int)
    tree = linkage(x, method='average', metric='euclidean')
    return cut_tree(tree, n_clusters=np.arange(maximum, 0, -1))[:, ::-1]


def _pool(edges, labels):
    import torch
    prior, counts = edges
    k = int(labels.max()) + 1
    assignment = torch.as_tensor(labels, device=prior.device, dtype=torch.int64)
    onehot = torch.nn.functional.one_hot(assignment, k).double()
    marginal = prior @ onehot
    aggregate = onehot.T @ (counts @ onehot)
    return (*_fit((marginal, aggregate)), prior / marginal[assignment])


def _loss_gain(fit, labels, triples):
    import torch
    prior = fit[0]
    index = torch.tensor([*labels, -1], device=prior.device)
    lifts = []
    for batch in triples.split(8192):
        left, right, target = index[batch].T
        scores = _predict(fit[:4], left, right)
        conditional = scores.gather(1, target.clamp_min(0)[:, None]).ravel() / scores.sum(1)
        lifts.append(torch.where(target >= 0, (conditional / prior[target]).log(), 0.))
    return torch.cat(lifts).cpu().numpy()


def _select(groups, device):
    import torch
    pieces = np.array_split(np.random.default_rng(5201).permutation(len(groups)), 3)
    inputs = []
    for piece in pieces:
        check = set(map(int, piece))
        runs = [s for j, g in enumerate(groups) if j not in check for s in g]
        ids = _inventory(runs)
        triples, group_id = [], []
        for j in piece:
            for s in groups[j]:
                for i in range(1, len(s)-1):
                    triples.append([ids.get(t, -1) for t in (s[i-1], s[i+1], s[i])])
                    group_id.append(int(j))
        inputs.append((ids, runs, torch.tensor(triples, device=device), group_id))
    maximum = min(MAX_K, *(len(item[0]) for item in inputs))
    gains = np.zeros((maximum, len(groups)))
    partitions = []
    for ids, runs, triples, group_id in inputs:
        edges = _edges(*_encode(ids, runs), device)
        cuts = _cuts(_fit(edges), maximum)
        partitions.append((ids, cuts))
        n = np.bincount(group_id, minlength=len(groups))
        for i, labels in enumerate(cuts.T):
            lift = _loss_gain(_pool(edges, labels), labels, triples)
            totals = np.bincount(group_id, weights=lift, minlength=len(groups))
            gains[i, n > 0] = totals[n > 0] / n[n > 0]
    means = gains.mean(axis=1)
    errors = gains.std(axis=1, ddof=1) / np.sqrt(len(groups))
    best = int(means.argmax())
    chosen = int(np.flatnonzero(means >= means[best] - errors[best] - 1e-12)[0])
    stats = []
    for i in range(maximum):
        stability = []
        for a, (left, x) in enumerate(partitions):
            for right, y in partitions[:a]:
                shared = [t for t in left if t in right]
                if len(shared) < 3:
                    continue
                first = [x[left[t], i] for t in shared]
                second = [y[right[t], i] for t in shared]
                if 1 < len(set(first)) < len(shared) and 1 < len(set(second)) < len(shared):
                    stability.append(float(adjusted_rand_score(first, second)))
        stats.append(dict(k=i+1, mean_log_lift=float(means[i]), se=float(errors[i]), fold_pair_agreement=stability))
    return chosen+1, stats


def _intrinsic(fit):
    import torch
    profiles = fit[3]
    n = len(profiles)
    ceiling = min(n-1, MAX_K)
    if ceiling < 2:
        return np.zeros(n, dtype=int), [0.]
    distances = torch.cdist(profiles, profiles)
    distances.fill_diagonal_(0.)
    upper = np.triu_indices(n, 1)
    tree = linkage(distances.cpu().numpy()[upper], method='average')
    cuts = cut_tree(tree, n_clusters=np.arange(ceiling, 0, -1))[:, ::-1]
    scores = [fit[0].new_zeros(())]
    for k in range(2, ceiling+1):
        group = torch.as_tensor(cuts[:, k-1], device=profiles.device, dtype=torch.int64)
        members = torch.nn.functional.one_hot(group, k).double()
        sizes = members.sum(0)
        d = distances @ members
        within = d.gather(1, group[:, None]).ravel() / (sizes[group]-1).clamp_min(1)
        nearest = (d / sizes).masked_fill(members.bool(), torch.inf).min(1).values
        raw = (nearest - within) / torch.maximum(within, nearest).clamp_min(1e-12)
        scores.append(fit[0] @ raw.masked_fill(sizes[group] < 2, 0.))
    scores = torch.stack(scores).cpu().numpy().tolist()
    return cuts[:, int(np.argmax(scores))], scores


def _structure(fit, ids, runs, device):
    labels, curve = _intrinsic(fit)
    flat, boundaries = _encode(ids, runs)
    controls = []
    rng = np.random.default_rng(5203)
    for _ in range(19):
        shuffled = _fit(_edges(rng.permutation(flat), boundaries, device))
        controls.append(max(_intrinsic(shuffled)[1]))
    if max(curve) <= max(controls) + 1e-12:
        labels = np.zeros(len(ids), dtype=int)
    k = int(labels.max()) + 1
    members = [[s for s in ids if labels[ids[s]] == g] for g in range(k)]
    return labels, dict(groups=k, at_search_limit=k == len(curve), members=members,
                        silhouette_by_k=curve, global_null_maxima=controls)


def _scramble(groups):
    values = list(chain.from_iterable(chain.from_iterable(groups)))
    indices = iter(np.random.default_rng(5202).permutation(len(values)))
    return [[[values[next(indices)] for _ in s] for s in g] for g in groups]


def _discovery(name, train, val, device, stage):
    groups = [g for g in _runs(train) if any(len(seq) >= 3 for seq in g)]
    runs = list(chain.from_iterable(groups))
    cases = _cases(val)
    key = _key(name+'-discovery', train, cases)
    audit = dict(eligible_groups=len(groups), **key)
    path = stage / (name+'-groups.json')
    if len(groups) < 3 or not cases or not 2 <= len(_inventory(runs)) <= MAX_TYPES:
        reason = f'Need three training groups, one validation group with interior signs and 2–{MAX_TYPES} types'
        json_write(path, dict(audit, reason=reason))
        return _blocked(key, ['discovered', 'global_shuffle', 'frequency', 'unpooled', 'silhouette'], reason)
    rows, scores = [], {}
    for method, sample in [('discovered', groups), ('global_shuffle', _scramble(groups))]:
        k, stats = _select(sample, device)
        runs = list(chain.from_iterable(sample))
        ids = _inventory(runs)
        edges = _edges(*_encode(ids, runs), device)
        fit = _fit(edges)
        labels = _cuts(fit, k)[:, -1]
        pooled = _pool(edges, labels)
        scores[method] = _credit(ids, cases, pooled, labels)
        rows.append(dict(key, metric='groups', method=method, value=k))
        members = [[s for s in ids if labels[ids[s]] == g] for g in range(k)]
        audit[method] = dict(groups=k, at_search_limit=k == len(stats), candidates=stats, members=members)
        if method == 'discovered':
            audit.update(train_types=len(ids), unseen_targets=sum(c[-1] not in ids for c in cases))
            scores['unpooled'] = _credit(ids, cases, fit)
            labels, audit['silhouette'] = _structure(fit, ids, runs, device)
            scores['silhouette'] = _credit(ids, cases, _pool(edges, labels), labels)
            rows.append(dict(key, metric='groups', method='silhouette', value=audit['silhouette']['groups']))
            single = np.zeros(len(ids), dtype=np.int64)
            scores['frequency'] = _credit(ids, cases, _pool(edges, single), single)
    rows.extend(_score(key, cases, scores, audit))
    json_write(path, audit)
    return rows


def _known(data, arm, device, stage, windows):
    rows = []
    for name in ['sicily-greek', 'lire']:
        if name not in data:
            continue
        train, val = cohort(data, name, arm)
        _check(name, train, val)
        if windows:
            rows.extend(_window_panel(name, train, val, device, stage, True))
        else:
            rows.extend(_discovery(name, train, val, device, stage))
    return rows


def p51(data, arm, device, stage):
    return _known(data, arm, device, stage, True)


def p52(data, arm, device, stage):
    return _known(data, arm, device, stage, False)


def external(name, train, val, device, stage):
    _check(name, train, val)
    return _window_panel(name, train, val, device, stage, False) + _discovery(name, train, val, device, stage)
