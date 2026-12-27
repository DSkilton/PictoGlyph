"""P39. Replay royal decrees and test Greek genre transfer on a separate panel."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from random import Random
from statistics import fmean

from ..pg_canopus_transfer.evaluate import rank
from ..pg_context_learning import alignment
from ..pg_contextual_research.comparisons import write_records
from . import context


GENRES = ("legal", "funerary")


def _matched(rows, reference):
    """Draw intact groups with exactly the same multiplicities as the exclusion arm."""
    counts = Counter(r[0] for r in rows)
    sizes = Counter(Counter(r[0] for r in reference).values())
    strata = defaultdict(list)
    for group, n in counts.items():
        strata[n].append(group)
    rng = Random(3917)
    chosen = {g for n, k in sorted(sizes.items()) for g in rng.sample(strata[n], k)}
    return [r for r in rows if r[0] in chosen]


def _conditions(train, genre):
    available = [r for r in train if r[4]["document_type"]]
    excluded = [r for r in available if r[4]["document_type"] != genre]
    return {"genre_available": available, "genre_excluded": excluded,
            "size_matched_random": _matched(available, excluded)}


def _genre(train, held, genre, device, output):
    candidates = sorted({r[3] for r in held})
    indexes = {target: i for i, target in enumerate(candidates)}
    queries = [r for r in held if r[4]["document_type"] == genre]
    digest = sha256(json.dumps([queries, candidates], sort_keys=True).encode()).hexdigest()
    info = dict(dataset=f"sicily-greek-english-{genre}", n=len(queries), eval_sha256=digest)
    conditions = _conditions(train, genre)
    reason = ""
    if not queries or len(candidates) < 2:
        reason = f"Need {genre} validation queries and two distinct English candidates."
    elif len(conditions["genre_available"]) == len(conditions["genre_excluded"]):
        reason = f"No {genre} training examples in this arm. Cannot measure the effect of excluding them."
    elif any(len({r[0] for r in sample}) < 2 or len({r[3] for r in sample}) < 2 for sample in conditions.values()):
        reason = "Need two groups and distinct translations in every training condition."
    if reason:
        names = [name + suffix for name in conditions for suffix in ("", "_shuffled")] + ["chance"]
        return [dict(info, method=name, metric=metric, value=None, train_n=0, status="BLOCKED_DATA", reason=reason)
                for name in names for metric in ("mrr", "top1", "top3")]
    results, details, samples = [], [], []
    for condition, sample in conditions.items():
        samples.append(dict(condition=condition, training_groups=sorted({r[0] for r in sample}), train_n=len(sample),
                            within_genre=sum(r[4]["document_type"] == genre for r in sample)))
        scores, support = context._scores(sample, [r[2] for r in queries], None, candidates, device, text_only=True)
        if condition == "genre_excluded":
            scores["chance"] = scores["text_only"] * 0
        for method, matrix in scores.items():
            name = condition if method == "text_only" else f"{condition}_shuffled"
            if method == "chance":
                name = "chance"
            predictions = []
            for query, line in zip(queries, matrix, strict=True):
                answer = indexes[query[3]]
                predictions.append(dict(group=query[0], identity=query[1], method=name, answer=answer,
                                        candidates=len(candidates), target_in_vocabulary=bool(support[answer]),
                                        **rank(line, answer)))
            details.extend(predictions)
            for key, metric in (("rr", "mrr"), ("top1", "top1"), ("top3", "top3")):
                results.append(dict(info, method=name, metric=metric, train_n=len(sample) if name != "chance" else 0,
                                    value=fmean(r[key] for r in predictions)))
    write_records(output / f"{genre}-queries.jsonl", details)
    write_records(output / f"{genre}-training.jsonl", samples)
    return results


def p39(data, arm, device, output):
    replay = alignment.run(data["rosetta"], data["canopus"], arm, device, output)
    rows = [dict(r, dataset="royal-replay-" + r["dataset"]) for r in replay]
    fit, held = context.panels(data, arm)
    for genre in GENRES:
        rows.extend(_genre(fit.get("en", []), held.get("en", []), genre, device, output))
        rows.append(dict(dataset=f"egyptian-greek-{genre}", method="genre_excluded", metric="mrr", train_n=0, n=0,
                         eval_sha256="", value=None, status="BLOCKED_DATA",
                         reason=f"No reviewed Egyptian and Greek parallel {genre} passages available."))
    return rows
