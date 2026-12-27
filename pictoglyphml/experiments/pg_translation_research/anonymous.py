"""P42. Recover token links using only recurrence in paired passages."""
from collections import defaultdict
from itertools import permutations
from statistics import fmean

import numpy as np

from ..pg_context_learning.roles import _digest, _write
from ..pg_rosetta_research import align
from ..pg_rosetta_research.study import save


def _occurrence(rows, device):
    import torch
    vocab = {}
    for row in rows:
        for token in row:
            vocab.setdefault(token, len(vocab) + 1)
    matrix = np.zeros((len(vocab) + 1, len(rows)), dtype=np.float64)
    for j, row in enumerate(rows):
        for token in row:
            matrix[vocab[token], j] += 1
    return vocab, torch.as_tensor(matrix, device=device)


def _fit(pairs, device, fold):
    """No spellings, stream names, word links, token order or external vocabularies."""
    from torch.nn.functional import normalize
    if len(pairs) < 2 or any(not a or not b for a, b in pairs):
        raise ValueError("Need multiple complete parallel sections")
    x, y = zip(*pairs)
    left, a = _occurrence(x, device)
    right, b = _occurrence(y, device)
    order = np.random.default_rng(420 + fold).permutation(len(pairs))
    shift = np.empty_like(order)
    shift[order] = np.roll(order, 1)
    freq = -(a.sum(1)[:, None] / a.sum() - b.sum(1)[None, :] / b.sum()).abs()
    u, v = (normalize((t > 0).double(), dim=1) for t in (a, b))
    association = (u @ v.T).cpu().numpy()
    shuffled = (u @ v[:, shift.tolist()].T).cpu().numpy()
    frequency = freq.cpu().numpy()
    frequency[0, :] = 0

    def predict(query, candidates):
        i = [left.get(w, 0) for w in query]
        j = [right.get(w, 0) for w in candidates]
        block = np.ix_(i, j)
        position = -align.relative_distance(len(i), len(j))
        scores = association[block]
        control = shuffled[block]
        return dict(chance=np.zeros_like(scores), frequency=frequency[block], position=position,
                    recurrence=scores, rotated=control, recurrence_position=scores + position,
                    rotated_position=control + position), i, j

    return predict, shift.tolist()


def _direction(x, y, gold, arm, device):
    ids = sorted(x.keys() & y.keys())
    audit, records, seen = [], [], set()
    for fold in range(align.FOLDS):
        train, held = align.partition(ids, fold, arm)
        if seen.intersection(held) or set(train).intersection(held):
            raise ValueError("Invalid anonymous split")
        seen.update(held)
        predict, order = _fit([(x[k], y[k]) for k in train], device, fold)
        audit.append(dict(train=train, held=held, rotated_targets=[train[i] for i in order]))
        for k in held:
            matrices, a, b = predict(x[k], y[k])
            for i, targets in sorted(gold.get(k, {}).items()):
                if not 0 <= i < len(a) or not targets or any(not 0 <= j < len(b) for j in targets):
                    raise ValueError("Invalid scoring key")
                votes = {}
                for method, matrix in matrices.items():
                    values = matrix[i]
                    leaders = np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-12))
                    votes[method] = dict(top1=align.credit(values, targets), tied=len(leaders),
                                         first=int(leaders[0]) if len(leaders) == 1 else None)
                records.append(dict(section=k, query=i, targets=sorted(targets), fold=fold, candidates=len(b),
                                    source_seen=bool(a[i]), any_target_seen=any(b[j] for j in targets), methods=votes))
    if seen != set(ids) or not records:
        raise ValueError("Incomplete anonymous recovery")
    return records, audit


def p42(data, arm, device, output):
    if arm not in align.ARMS:
        raise ValueError("Unknown training arm")
    corpus = data["rosetta"]
    results, audit, details = [], {}, []
    for a, b in permutations("HDG", 2):
        x, y = corpus.texts[a], corpus.texts[b]
        gold = {k: corpus.gold.get((a, b, k), {}) for k in x.keys() & y.keys()}
        rows, splits = _direction(x, y, gold, arm, device)
        audit[a + b] = splits
        stamp = _digest([(r["section"], r["fold"], r["query"], r["candidates"], r["targets"]) for r in rows])
        info = dict(dataset="anonymous-" + a + b, n=len(rows), eval_sha256=stamp,
                    train_n=fmean(len(s["train"]) for s in splits), known_queries=sum(r["source_seen"] for r in rows),
                    known_answers=sum(r["any_target_seen"] for r in rows))
        for method in rows[0]["methods"]:
            grouped = defaultdict(list)
            for r in rows:
                grouped[r["section"]].append(r["methods"][method]["top1"])
            results.append(dict(info, method=method, metric="top1", value=fmean(r["methods"][method]["top1"] for r in rows)))
            results.append(dict(info, method=method, metric="equal_section_top1", value=fmean(map(fmean, grouped.values()))))
        details.extend(dict(r, direction=a + b) for r in rows)
    save(output / "folds.json", audit)
    _write(output / "decisions.jsonl", details)
    return results
