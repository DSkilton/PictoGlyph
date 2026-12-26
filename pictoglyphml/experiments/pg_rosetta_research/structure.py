"""P28 diagnostic using matched sections but no word links or shared alphabet."""

from itertools import combinations

import numpy as np


def graph(sections):
    sets = [set(seq) for seq in sections]
    return np.array([[len(a & b)/len(a | b) for a in sets] for b in sets])


def compare(first, second, repeats=1999):
    """Compare the two overlap graphs. Permute section labels, keeping both axes together."""
    ids = sorted(first.keys() & second.keys())
    n = len(ids)
    left, right = ([stream[i] for i in ids] for stream in (first, second))
    if n < 8 or not all(left + right):
        raise ValueError("Too few nonempty aligned sections")
    ix = np.triu_indices(n, 1)
    a, b = graph(left), graph(right)
    x, y = a[ix], b.copy()
    x -= x.mean()
    y -= y[ix].mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y[ix])
    if not scale:
        return {"status": "BLOCKED_DATA", "n": n}

    def correlation(order):
        return float((x @ y[order[ix[0]], order[ix[1]]])/scale)

    observed = correlation(np.arange(n))
    bins = np.array_split(np.argsort(list(map(len, right)), kind="stable"), 4)
    rng = np.random.default_rng(617)
    unrestricted, within = [], []
    for _ in range(repeats):
        unrestricted.append(correlation(rng.permutation(n)))
        order = np.arange(n)
        for indices in bins:
            order[indices] = rng.permutation(indices)
        within.append(correlation(order))

    def reference(values):
        return {"mean": float(np.mean(values)), "at_least_observed": sum(v >= observed - 1e-12 for v in values)}

    return {"status": "COMPLETE", "n": n, "correlation": observed, "repeats": repeats,
            "sections": ids, "graphs": [a.round(5).tolist(), b.round(5).tolist()],
            "shuffle": reference(unrestricted), "within_length_quartiles": reference(within)}


def run(texts):
    return {a+b: compare(texts[a], texts[b]) for a, b in combinations("HDG", 2)}
