from collections import defaultdict
import numpy as np

from .data import normalise


def ranking(query, reference, qrows, rrows, relevance="label", exclude_group=True, top=10):
    query, reference = normalise(query), normalise(reference)
    details = []
    for i, row in enumerate(qrows):
        scores = reference @ query[i]
        eligible = np.array([not exclude_group or item["group"] != row["group"] for item in rrows])
        if relevance == "id":
            relevant = np.array([item["id"] == row["id"] for item in rrows])
        else:
            relevant = np.array([bool(row.get(relevance)) and item.get(relevance) == row[relevance] for item in rrows])
        valid = np.flatnonzero(eligible)
        order = valid[np.argsort(-scores[valid], kind="stable")]
        hits = relevant[order]
        ranks = np.flatnonzero(hits)
        details.append({"id": row["id"], "group": row["group"], "label": row["label"], "supported": bool(ranks.size), "top_score_ties": int(np.isclose(scores[order], scores[order[0]], atol=1e-8, rtol=1e-6).sum()) if len(order) else 0, "rank": int(ranks[0] + 1) if ranks.size else 0, "rr": float(1 / (ranks[0] + 1)) if ranks.size else 0., "top1": float(bool(hits[:1].any())), "top5": float(bool(hits[:5].any())), "top10": float(bool(hits[:10].any())), "candidates": "|".join(rrows[j]["id"] for j in order[:top]), "scores": "|".join(f"{scores[j]:.6g}" for j in order[:top])})
    return details


def summary(rows, seed=17, bootstrap=200):
    if not rows:
        raise ValueError("Empty evaluation")
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    means = lambda key, sample: float(np.mean([r[key] for r in sample]))
    result = {"n": len(rows), "groups": len(groups), "support": means("supported", rows)}
    if all("top_score_ties" in row for row in rows):
        result["mean_top_score_ties"] = means("top_score_ties", rows)
    rng = np.random.default_rng(seed)
    labels = defaultdict(list)
    for row in rows:
        labels[row.get("label", "")].append(row)
    for key in ("rr", "top1", "top5", "top10"):
        result[key] = means(key, rows)
        result["macro_" + key] = float(np.mean([means(key, values) for values in labels.values()]))
        if bootstrap and len(groups) > 1:
            values = list(groups.values())
            sums = np.array([sum(r[key] for r in v) for v in values])
            counts = np.array([len(v) for v in values])
            indices = rng.integers(0, len(values), size=(bootstrap, len(values)))
            draws = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
            result[key + "_ci95"] = np.quantile(draws, [.025, .975]).tolist()
    if all(isinstance(r.get("confidence"), (int, float)) for r in rows):
        confidence = np.array([r["confidence"] for r in rows])
        correct = np.array([r["top1"] for r in rows])
        bins = np.minimum(9, np.floor(confidence*10).astype(int))
        result["ece_10"] = float(sum((bins == k).mean() * abs(confidence[bins == k].mean() - correct[bins == k].mean()) for k in set(bins)))
        result["selective"] = {str(t): {"coverage": float((confidence >= t).mean()), "accuracy": float(correct[confidence >= t].mean()) if (confidence >= t).any() else None} for t in (.5, .7, .9)}
    return result


def ranked_labels(scores, classes, rows, probabilities=False):
    results = []
    for score, row in zip(scores, rows, strict=True):
        order = np.argsort(-score, kind="stable")
        matches = np.flatnonzero(np.asarray(classes)[order] == row["label"])
        rank = int(matches[0] + 1) if len(matches) else 0
        results.append({"id": row["id"], "group": row["group"], "label": row["label"], "supported": bool(rank), "rank": rank, "rr": 1 / rank if rank else 0., "top1": float(rank == 1), "top5": float(0 < rank <= 5), "top10": float(0 < rank <= 10), "candidates": "|".join(np.asarray(classes)[order[:10]]), "scores": "|".join(f"{score[j]:.6g}" for j in order[:10]), "confidence": float(score[order[0]]) if probabilities else ""})
    return results


def shuffled_indices(rows, seed, field="source"):
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        buckets[row.get(field, "")].append(i)
    permutation = np.arange(len(rows))
    for indices in buckets.values():
        shuffled = rng.permutation(indices)
        if len(shuffled) > 1:
            permutation[shuffled] = np.roll(shuffled, 1)
    return permutation


def retrieval_comparison(details, seed):
    return {key: summary(value, seed) for key, value in details.items()}
