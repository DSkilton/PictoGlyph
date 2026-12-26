"""Blind passage ranking first. Read reference keys only to score proposed matches."""

import math
import random
from statistics import fmean

import numpy as np

from ..pg_rosetta_research.align import relative_distance


def rank(scores, answer):
    """Expected credit under uniform random tie breaks, including at the k boundary."""
    values = np.asarray(scores)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite evidence")
    tied = np.isclose(values, values[answer], rtol=0, atol=1e-12)
    first = int(((values > values[answer]) & ~tied).sum()) + 1
    last = first + int(tied.sum()) - 1
    return {"top1": float(first == 1)/(last-first+1), "top3": max(0, min(3, last)-first+1)/(last-first+1),
            "rr": fmean(1/k for k in range(first, last+1)), "first": first, "last": last}


def candidates(texts, seed):
    keys = sorted(texts)
    random.Random(seed).shuffle(keys)
    return keys, [texts[k] for k in keys]


def matrix(weights, a, b):
    return weights[np.ix_(a, b)]


def lexical(weights):
    return float((weights.max(axis=1).mean()+weights.max(axis=0).mean())/2)


def predict(frozen, left, right, null=False):
    """Only anonymous token sequences enter the ranker. No dates, labels, glosses or IDs."""
    if not all(left) or not all(right):
        raise ValueError("Empty passage")
    shape = (len(left), len(right))
    scores = {key: np.empty(shape) for key in ("length", "lexical", "combined", "linked", "literal", "shuffled")}
    controls = np.empty((len(frozen.shuffled), *shape)) if null else None
    for i, x in enumerate(left):
        source = frozen.source.map(x)
        for j, y in enumerate(right):
            target = frozen.target.map(y)
            a, b = frozen.model.encode(source, target)
            length = -abs(math.log(len(y)/(len(x)*frozen.model.ratio)))
            learnt = lexical(matrix(frozen.model.strength, a, b))
            scores["length"][i, j] = length
            scores["lexical"][i, j] = learnt
            scores["combined"][i, j] = length+learnt
            scores["linked"][i, j] = length+lexical(matrix(frozen.linked, a, b))
            scores["literal"][i, j] = length+lexical(frozen.model.evidence(x, y))
            if null:
                controls[:, i, j] = [length+lexical(matrix(w, a, b)) for w in frozen.shuffled]
                scores["shuffled"][i, j] = controls[0, i, j]
            else:
                scores["shuffled"][i, j] = length+lexical(matrix(frozen.shuffled[0], a, b))
    return scores, controls


def top_credit(scores, gold):
    mask = np.isclose(scores, scores.max(axis=-1, keepdims=True), rtol=0, atol=1e-12)
    return (mask/mask.sum(axis=-1, keepdims=True))[..., np.arange(len(gold)), gold].mean(axis=-1)


def evaluate(frozen, clauses, cohort):
    if cohort not in {"kom-all", "kom-common", "tanis-common"}:
        raise ValueError("Unknown witness comparison")
    witness = "tanis" if cohort == "tanis-common" else "kom"
    pool = [c for c in clauses if cohort == "kom-all" or "tanis" in c.greek]
    texts = {"D": {c.key: c.demotic for c in pool}, "G": {c.key: c.greek[witness] for c in pool}}
    x, y = frozen.direction
    qi, left = candidates(texts[x], 142)
    ci, right = candidates(texts[y], 881)
    n = len(pool)
    if n < 4 or len(qi) != n or len(ci) != n:
        raise ValueError("Duplicate or missing evaluation IDs")
    scores, control = predict(frozen, left, right, null=cohort == "kom-all" and frozen.arm == "full")
    gold = [ci.index(k) for k in qi]
    common = {"cohort": cohort, "direction": frozen.direction, "arm": frozen.arm}
    rows, details = [], []
    for method, values in scores.items():
        records = []
        for key, line, positive in zip(qi, values, gold):
            ranking = rank(line, positive)
            leaders = [ci[i] for i in np.flatnonzero(np.isclose(line, line.max(), rtol=0, atol=1e-12))]
            ranking.update(id=key, predicted=" ".join(sorted(leaders)))
            records.append(ranking)
            details.append({**common, "method": method, **ranking})
        rows.append({**common, "method": method, "n": n, "chance": 1/n,
                     **{m: fmean(row[m] for row in records) for m in ("top1", "top3", "rr")}})
    diagnostic = {}
    if control is not None:
        null = top_credit(control, gold)
        observed = float(top_credit(scores["combined"], gold))
        baseline = float(top_credit(scores["length"], gold))
        coverage = {}
        for lang, docs, lookup in [(x, left, frozen.source), (y, right, frozen.target)]:
            tokens = [t for doc in docs for t in doc]
            coverage[lang] = {"tokens": len(tokens), "literal": sum(t in lookup.exact for t in tokens),
                              "mapped": sum(t in lookup.exact for t in lookup.map(tokens))}
        diagnostic = {"coverage": coverage, "shuffles": null.tolist(), "mean_shuffled": float(null.mean()),
                      "at_least_combined": int(np.sum(null >= observed - 1e-12)),
                      "combined": observed, "length": baseline}
    return rows, details, diagnostic


def probes(frozen, clauses, spec):
    """Exploratory word retrieval in a known clause. A row without positive evidence abstains."""
    rows = []
    index = {c.key: c for c in clauses}
    for ref in spec:
        c = index[ref["id"]]
        left, right = c.demotic, c.greek["kom"]
        i, j = int(ref["d_index"]), int(ref["g_offset"])
        if not 0 <= i < len(left) or not 0 <= j < len(right):
            raise ValueError("Word offset outside passage")
        if frozen.direction == "GD":
            i, j, left, right = j, i, right, left
        a, b = frozen.model.encode(frozen.source.map(left), frozen.target.map(right))
        learned = matrix(frozen.model.strength, a, b)[i]
        position = -5*relative_distance(len(left), len(right))[i]
        leaders = np.flatnonzero(np.isclose(learned, learned.max(), atol=1e-12, rtol=0))
        abstain = bool(learned.max() <= 1e-12)
        rows.append({**ref, "direction": frozen.direction, "query": left[i], "expected": right[j],
                     "query_seen": bool(a[i]), "answer_seen": bool(b[j]), "abstain": abstain,
                     "lexical_choices": "" if abstain else " | ".join(f"{k} {right[k]}" for k in leaders),
                     "lexical_top1": 0.0 if abstain else rank(learned, j)["top1"],
                     "position_top1": rank(position, j)["top1"], "combined_top1": rank(position+learned, j)["top1"]})
    return rows
