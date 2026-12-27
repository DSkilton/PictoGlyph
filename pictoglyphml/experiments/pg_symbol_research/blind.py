"""P49. Anonymous sign contexts. Spelling and reference classes stay in the scorer."""

from itertools import combinations
from random import Random

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import adjusted_rand_score

from ..pg_context_learning.study import cohort
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint


def _streams(rows):
    if any(not r.get('ordered') or [x for seq in r['sequences'] for x in seq] != r['tokens'] for r in rows):
        raise ValueError('Require ordered streams with intact boundaries')
    return [seq for r in rows for seq in r['sequences']]


def _encode(train):
    streams = _streams(train)
    ids = {token: i for i, token in enumerate(dict.fromkeys(t for s in streams for t in s))}
    if not 2 <= len(ids) <= 256:
        raise ValueError('Expected a compact sign inventory')
    return ids, [[ids[x] for x in s] for s in streams]


def _flatten(streams):
    runs = np.repeat(np.arange(len(streams)), list(map(len, streams)))
    return np.concatenate(streams).astype(np.int64), runs


def _fit(streams, device):
    return _fit_flat(*_flatten(streams), device)


def _fit_flat(tokens, runs, device):
    import torch
    freq = np.bincount(tokens)
    size = len(freq)
    adjacency = (tokens[:-1] * size + tokens[1:])[runs[:-1] == runs[1:]]
    counts = np.bincount(adjacency, minlength=size**2).reshape(size, size)
    edges = torch.as_tensor(counts, device=device)
    prior = torch.as_tensor(freq / freq.sum(), device=device)
    def conditional(matrix):
        return (matrix + prior) / (matrix.sum(1, keepdim=True) + 1)
    left, right = conditional(edges.T), conditional(edges)
    signatures = torch.cat([left.sqrt(), right.sqrt()], dim=1)
    return prior, left, right, (signatures @ signatures.T / 2).cpu().numpy()


def _scores(fit, contexts):
    import torch
    prior, left, right, _ = fit
    l, r = torch.tensor(contexts, device=prior.device).T
    left_vote = torch.where((l >= 0)[:, None], right[l], prior)
    right_vote = torch.where((r >= 0)[:, None], left[r], prior)
    return (left_vote * right_vote / prior).cpu().numpy()


def _credit(scores, y, k):
    score = scores[np.arange(len(y)), y][:, None]
    before = (scores > score + 1e-12).sum(1)
    tied = (np.abs(scores - score) <= 1e-12).sum(1)
    return np.where(y < 0, 0, np.clip((k - before) / tied, 0, 1))


def _letters(dataset):
    if dataset == 'sicily-greek':
        return 'αεηιουω', 'βγδζθκλμνξπρστφχψ'
    if dataset == 'lire':
        return 'AEO', 'BCDFGHKLMNPQRSTXZ'
    raise ValueError(dataset)


def _auc(truth, scores):
    labels = np.asarray(truth, dtype=bool)
    n, m = int(labels.sum()), int((~labels).sum())
    if not n or not m:
        raise ValueError('Need same-class and different-class pairs')
    ranks = rankdata(np.round(scores, 12))
    return float((ranks[labels].sum() - n * (n + 1) / 2) / (n * m))


def _group(fit):
    """Split the dominant context axis at zero before any letter classes are opened."""
    masses = fit[0].cpu().numpy()
    centre = np.eye(len(masses)) - masses[None, :]
    weighted = np.sqrt(masses[:, None]) * centre
    kernel = weighted @ fit[-1] @ weighted.T
    eig, vectors = np.linalg.eigh(kernel)
    if eig[-1] <= 1e-12:
        return np.zeros(len(masses), dtype=bool)
    axis = vectors[:, -1]
    return axis * axis[np.argmax(np.abs(axis))] > 0


def _permutations(streams, device, repeats):
    tokens, runs = _flatten(streams)
    rng = np.random.default_rng(4937)
    for _ in range(repeats):
        within = np.lexsort((rng.random(len(tokens)), runs))
        yield {'within': _fit_flat(tokens[within], runs, device),
               'global': _fit_flat(rng.permutation(tokens), runs, device)}


def _structure(dataset, ids, held, fits, stage, train_n, streams, device):
    assignments = {k: _group(fit) for k, fit in fits.items()}
    vowels, consonants = _letters(dataset)
    signs = sorted(set(held).intersection(vowels + consonants))
    pairs = list(combinations(signs, 2))
    key = dict(dataset=dataset + '-blind-classes', metric='pair_auc', train_n=train_n,
               n=len(pairs), eval_sha256=fingerprint([a+b for a, b in pairs]))
    labels_key = dict(key, n=len(signs), metric='adjusted_rand', eval_sha256=fingerprint(signs))
    methods = ('context', 'frequency', 'shuffled', 'global_shuffle')
    if min(len(set(signs).intersection(group)) for group in (vowels, consonants)) < 2 or not set(signs) <= ids.keys():
        return [dict(info, method=m, status='BLOCKED_DATA', reason='Need both classes and all scored forms in training',
                     value=None) for info, names in ((key, methods), (labels_key, assignments)) for m in names]
    freq = np.log(fits['context'][0].cpu().numpy())
    matrices = {k: v[-1] for k, v in fits.items()}
    matrices['frequency'] = -np.abs(freq[:, None] - freq[None, :])
    predictions = {m: [float(mat[ids[a], ids[b]]) for a, b in pairs] for m, mat in matrices.items()}
    gold = [(a in vowels) == (b in vowels) for a, b in pairs]
    rows = [dict(key, method=m, value=_auc(gold, predictions[m])) for m in methods]
    partition = {}
    for method, cluster in assignments.items():
        groups = [int(cluster[ids[t]]) for t in signs]
        partition[method] = [[t for t, g in zip(signs, groups) if g == c] for c in [0,1]]
        ari = adjusted_rand_score([t in vowels for t in signs], groups)
        rows.append(dict(labels_key, method=method, value=float(ari)))
    controls = {'within': [], 'global': []}
    for draw in _permutations(streams, device, 99):
        for kind, fit in draw.items():
            cluster = _group(fit)
            ari = adjusted_rand_score([t in vowels for t in signs], [cluster[ids[t]] for t in signs])
            auc = _auc(gold, [fit[-1][ids[a], ids[b]] for a, b in pairs])
            controls[kind].append(dict(adjusted_rand=float(ari), pair_auc=auc))
    for kind, draws in controls.items():
        for panel in (key, labels_key):
            rows.append(dict(panel, method=kind + '_mean99', value=float(np.mean([r[panel['metric']] for r in draws]))))
    rng = Random(4913)
    null = []
    for _ in range(199):
        group = set(rng.sample(signs, len(set(signs).intersection(vowels))))
        null.append(_auc([(a in group) == (b in group) for a, b in pairs], predictions['context']))
    json_write(stage / f'{dataset}-pairs.json', dict(pairs=pairs, partition=partition, predictions=predictions, same_class=gold,
               training_controls=controls, label_permutations=null, null_mean=float(np.mean(null)), scoring_vowels=vowels, scoring_consonants=consonants))
    return rows


def _run(dataset, train, val, device, stage):
    ids, streams = _encode(train)
    _streams(val)
    shuffled = [s.copy() for s in streams]
    rng = Random(4901)
    for seq in shuffled:
        rng.shuffle(seq)
    fits = {'context': _fit(streams, device), 'shuffled': _fit(shuffled, device)}
    flat, runs = _flatten(streams)
    fits['global_shuffle'] = _fit_flat(np.random.default_rng(4902).permutation(flat), runs, device)
    cases = [(r['group'], j, i, seq[i-1], seq[i+1], seq[i]) for r in val for j, seq in enumerate(r['sequences'])
             for i in range(1, len(seq)-1)]
    if not cases:
        raise ValueError('No interior queries')
    contexts = [(ids.get(a, -1), ids.get(b, -1)) for *_, a, b, target in cases]
    scores = {m: _scores(fit, contexts) for m, fit in fits.items()}
    scores['frequency'] = np.broadcast_to(fits['context'][0].cpu().numpy(), scores['context'].shape)
    y = np.array([ids.get(c[-1], -1) for c in cases])
    key = dict(dataset=dataset + '-blind', n=len(cases), train_n=len(train),
               eval_sha256=fingerprint([repr(c) for c in cases]))
    rows, audit = [], {}
    group_ids = np.unique([c[0] for c in cases], return_inverse=True)[1].ravel()
    for method, s in scores.items():
        acc = _credit(s, y, 1)
        equal = np.bincount(group_ids, weights=acc) / np.bincount(group_ids)
        for metric, values in [('top1', acc), ('top3', _credit(s, y, 3)), ('equal_group_top1', equal)]:
            rows.append(dict(key, method=method, metric=metric, value=float(values.mean())))
        audit[method] = dict(top1_sum=float(acc.sum()), group_scores=equal.tolist())
    json_write(stage / f'{dataset}-recovery.json', dict(**key, training_signs=len(ids),
               unseen_targets=int((y < 0).sum()), groups=sorted({c[0] for c in cases}), results=audit))
    return rows + _structure(dataset, ids, [x for r in val for x in r['tokens']], fits, stage, len(train), streams, device)


def p49(data, arm, device, stage):
    return [row for dataset in ('sicily-greek', 'lire') if dataset in data
            for row in _run(dataset, *cohort(data, dataset, arm), device, stage)]
