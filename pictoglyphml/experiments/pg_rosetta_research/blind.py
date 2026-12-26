"""P30. Hide the script names, overlap of spellings, matching keys and document order."""

from collections import Counter
from itertools import combinations

import numpy as np


def profile(rows):
    """A language-independent frequency spectrum and per-passage recurrence fingerprints."""
    counts = Counter(word for row in rows for word in row)
    lexicon = {word: i for i, word in enumerate(counts)}
    matrix = np.zeros((len(rows), len(lexicon)))
    for i, row in enumerate(rows):
        for word, count in Counter(row).items():
            matrix[i, lexicon[word]] = count
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normed = matrix / norms
    overlap = normed @ normed.T
    np.fill_diagonal(overlap, -1)
    fingerprints = np.sort(overlap, axis=1)[:, 1:]
    lengths = np.log(matrix.sum(axis=1))
    spectrum = np.sort(matrix.sum(axis=0))[::-1] / matrix.sum()
    return spectrum, fingerprints, lengths - lengths.mean()


def similarity(a, b):
    """Bhattacharyya coefficient on sorted token frequencies, padded with zeros."""
    k = min(len(a), len(b))
    return float(np.sqrt(a[:k] * b[:k]).sum())


def compare(query, hidden):
    _, a, x = profile(query)
    _, b, y = profile(hidden)
    recurrence = np.abs(a[:, None, :] - b[None, :, :]).mean(axis=2)
    length = np.abs(x[:, None] - y[None, :])
    return {"recurrence": -recurrence, "length": -length}


def score(distribution, truth, permutations=1999):
    """No unique winner is chosen by the incidental order of the anonymous candidates."""
    top = np.isclose(distribution, distribution.max(axis=1, keepdims=True), rtol=0, atol=1e-12)
    weights = top / top.sum(axis=1, keepdims=True)
    idx = np.arange(len(truth))
    hits = weights[idx, truth].sum()
    rng = np.random.default_rng(4407)
    null = [weights[idx, rng.permutation(truth)].sum() for _ in range(permutations)]
    return {"correct_credit": float(hits), "top1": float(hits/len(truth)),
            "permutation_tail": (1+sum(bool(s >= hits-1e-12) for s in null))/(permutations+1)}


def closest_pair(samples):
    spectra = {label: profile(rows)[0] for label, rows in samples.items()}
    scores = {a+b: similarity(spectra[a], spectra[b]) for a, b in combinations(samples, 2)}
    return scores, [pair for pair, v in scores.items() if abs(max(scores.values()) - v) < 1e-12]


def matched_counts(rows, repeats=200):
    rng = np.random.default_rng(29)
    wins = Counter()
    pooled = {s: [tok for seq in stream for tok in seq] for s, stream in rows.items()}
    size = min(map(len, pooled.values()))
    for _ in range(repeats):
        subsamples = {s: [rng.choice(tokens, size=size, replace=False)] for s, tokens in pooled.items()}
        _, winners = closest_pair(subsamples)
        wins[winners[0] if len(winners) == 1 else "tie"] += 1
    return {"tokens_per_stream": size, "repeats": repeats, "wins": dict(wins)}


def run(texts):
    shared = sorted(set.intersection(*(set(t) for t in texts.values())))
    if len(shared) < 4:
        raise ValueError("Insufficient three-way coverage")
    rows = {s: [texts[s][i] for i in shared] for s in "HDG"}
    pair_scores, winners = closest_pair(rows)
    matched = matched_counts(rows)
    holdouts = {}
    for hidden in "HDG":
        others = sorted(set(rows) - {hidden})
        order = np.random.default_rng(6701).permutation(len(shared))
        candidates = [rows[hidden][j] for j in order]
        inputs = {s: compare(rows[s], candidates) for s in others}
        combined = {k: sum(d[k] for d in inputs.values())/len(inputs) for k in ("length", "recurrence")}
        results = {s: score(d["recurrence"], np.argsort(order)) for s, d in inputs.items()}
        results["fusion"] = score(combined["recurrence"], np.argsort(order))
        results["length"] = score(combined["length"], np.argsort(order))
        holdouts[hidden] = results
    return {"n": len(shared), "candidate_count": len(shared), "random": 1/len(shared),
            "shared_sections": shared, "matched_counts": matched, "frequency_similarity": pair_scores, "closest_pairs": winners,
            "expected_pair": "HD", "pair_correct": winners == ["HD"], "holdouts": holdouts}
