from collections import Counter, defaultdict
from itertools import combinations, product

import numpy as np
from sklearn.metrics import roc_auc_score

from ..data import Cohort, normalise
from ..experiments import alignment, geometry, view, dispatch
from ..metrics import ranking, shuffled_indices, summary


class BlockedData(ValueError):
    pass


DATE_BASES = {"manuscript_century", "production", "creation", "inscription_date", "copy_date"}
PARALLEL_KINDS = {"passage": "passage_alignment", "occurrence": "sign_correspondence"}


def known_date(row):
    if row.get("date_basis") not in DATE_BASES or not row.get("date_evidence") or not row.get("date_min") or not row.get("date_max"):
        return None
    return float(row["date_min"]), float(row["date_max"])


def reviewed_parallel(row, unit):
    return bool(row.get("parallel_id") and row.get("parallel_evidence") and row.get("reviewer") and row.get("evidence") and row.get("parallel_kind") == PARALLEL_KINDS[unit])


def audit(config):
    cohort = Cohort.create(config)
    unit = config.get("unit", "occurrence")
    result = {}
    for name, rows in (("train", cohort.train), ("validation", cohort.val)):
        by_group = defaultdict(list)
        for row in rows:
            by_group[row["group"]].append(row)
        result[name] = {"rows": len(rows), "groups": len(by_group), "scripts": dict(Counter(r["script"] for r in rows)), "text_linked": sum(bool(r.get("text") and r.get("text_evidence")) for r in rows), "sequence_linked": sum(bool(r.get("sequence_id") and r.get("position") and r.get("sequence_evidence") and r.get("label")) for r in rows), "reviewed_parallel": sum(reviewed_parallel(r, unit) for r in rows), "dated_rows": sum(known_date(r) is not None for r in rows), "dated_groups": sum(any(known_date(r) is not None for r in members) for members in by_group.values()), "date_coverage_by_group": {g: {"rows": len(rs), "recorded_any_date": sum(bool(r.get("date_min")) for r in rs), "eligible_dates": sum(known_date(r) is not None for r in rs), "date_bases": sorted({r.get("date_basis", "") for r in rs})} for g, rs in sorted(by_group.items())}}
    return {"unit": unit, "partitions": result, "reserved_excluded": len(cohort.reserved), "reserved_test_evaluated": False}


def relation(interval_a, interval_b, band):
    a, b = interval_a
    c, d = interval_b
    minimum = max(0., a - d, c - b)
    maximum = max(abs(a - d), abs(b - c))
    if maximum <= band:
        return 1
    if minimum > band:
        return 0
    return -1


def chronology(rows, features, band, seed, permutations):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if known_date(row) is not None:
            groups[row["group"]].append(i)
    records, centroids = [], []
    inconsistent = 0
    for group, indices in sorted(groups.items()):
        dates = {known_date(rows[i]) for i in indices}
        blocks = {(rows[i]["source"], rows[i]["script"]) for i in indices}
        if len(dates) != 1 or len(blocks) != 1:
            inconsistent += 1
            continue
        records.append((group, next(iter(blocks)), next(iter(dates))))
        centroids.append(np.mean(features[indices], axis=0))
    if len(records) < 4:
        raise BlockedData("Fewer than four held-out dated, consistently documented artefacts")
    eligible_artefacts = len(records)
    if len(records) > 200:
        picked = sorted(np.random.default_rng(seed).choice(len(records), 200, replace=False))
        records = [records[i] for i in picked]
        centroids = [centroids[i] for i in picked]
    vectors = normalise(centroids)
    pairs = [(i, j) for i, j in combinations(range(len(records)), 2) if records[i][1] == records[j][1]]
    if not pairs:
        raise BlockedData("No cross-artefact dates within matching source/script")
    i, j = np.asarray(pairs, dtype=int).T
    scores = np.einsum("ij,ij->i", vectors[i], vectors[j])
    intervals = [r[2] for r in records]
    actual = np.array([relation(intervals[x], intervals[y], band) for x, y in pairs])
    valid = actual != -1
    if min(sum(actual == 0), sum(actual == 1)) < 2:
        raise BlockedData("Date intervals do not supply at least two definite near and distant artefact pairs")
    observed = float(roc_auc_score(actual[valid], scores[valid]))
    buckets = defaultdict(list)
    for index, (_, block, _) in enumerate(records):
        buckets[block].append(index)
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(permutations):
        permutation = np.arange(len(records))
        for bucket in buckets.values():
            permutation[bucket] = rng.permutation(bucket)
        shuffled = np.array([relation(intervals[permutation[x]], intervals[permutation[y]], band) for x, y in pairs])
        use = shuffled != -1
        if len(set(shuffled[use])) == 2:
            null.append(float(roc_auc_score(shuffled[use], scores[use])))
    diagnostics = {"artefacts": len(records), "eligible_artefacts_before_cap": eligible_artefacts, "inconsistent_artefacts_excluded": inconsistent, "band_years": band, "positive_pairs": int(sum(actual == 1)), "negative_pairs": int(sum(actual == 0)), "ambiguous_pairs_excluded": int(sum(actual == -1)), "auc": observed, "null_mean": float(np.mean(null)) if null else None, "permutation_p_exploratory": (1 + sum(v >= observed for v in null)) / (1 + len(null)) if null else None, "valid_permutations": len(null), "caution": "Manuscript centroids, interval bounds, group-level source/script-stratified permutation; dependent pairs and catalogue bias remain. Not causal or a date predictor."}
    details = [{"group_a": records[x][0], "group_b": records[y][0], "date_a": str(intervals[x]), "date_b": str(intervals[y]), "similarity": float(score), "relation": int(target)} for (x, y), score, target in zip(pairs, scores, actual, strict=True)]
    return diagnostics, details


def context(tokens, index, radius, mode):
    left = tuple(tokens[max(0, index - radius):index])
    right = tuple(tokens[index + 1:index + 1 + radius]) if mode == "masked" else ()
    return left, right


def text_sequence(cohort, mode, radius, control, seed, max_tokens=50000):
    train = [r for r in cohort.train if r.get("text") and r.get("text_evidence")]
    validation = [r for r in cohort.val if r.get("text") and r.get("text_evidence")]
    if not train or not validation:
        raise BlockedData("No independently documented training and validation transcriptions")
    rng = np.random.default_rng(seed)
    unigram = Counter()
    contexts = defaultdict(Counter)
    for row in train:
        tokens = list(row["text"])
        if control == "shuffle":
            rng.shuffle(tokens)
        unigram.update(tokens)
        if radius:
            for index, symbol in enumerate(tokens):
                contexts[context(tokens, index, radius, mode)][symbol] += 1
    if len(unigram) < 2:
        raise BlockedData("Insufficient distinct transcription codepoints")
    vocabulary = sorted(unigram)
    fallback = sorted(vocabulary, key=lambda item: (-unigram[item], item))
    fallback_rank = {item: rank + 1 for rank, item in enumerate(fallback)}
    cache = {}
    details = []
    group_limit = max(1, max_tokens // len({r["group"] for r in validation}))
    group_counts = Counter()
    for row in validation:
        tokens = list(row["text"])
        for index, symbol in enumerate(tokens):
            if group_counts[row["group"]] >= group_limit:
                break
            group_counts[row["group"]] += 1
            key = context(tokens, index, radius, mode)
            if key not in cache:
                counts = contexts.get(key)
                observed = sorted(counts, key=lambda item: (-counts[item], -unigram[item], item)) if counts else []
                ranks = {item: rank + 1 for rank, item in enumerate(observed)}
                top = observed[:10]
                if len(top) < 10:
                    top += [item for item in fallback[:10 + len(observed)] if item not in ranks][:10 - len(top)]
                cache[key] = (ranks, top)
            ranks, top = cache[key]
            rank = ranks.get(symbol, 0)
            if not rank and symbol in fallback_rank:
                base = fallback_rank[symbol]
                rank = base + len(ranks) - sum(fallback_rank[item] < base for item in ranks)
            details.append({"id": f"{row['id']}:{index}", "group": row["group"], "label": f"U+{ord(symbol):04X}", "supported": rank > 0, "rank": rank, "rr": 1 / rank if rank else 0., "top1": float(rank == 1), "top5": float(0 < rank <= 5), "top10": float(0 < rank <= 10), "candidates": "|".join(f"U+{ord(item):04X}" for item in top)})
            if len(details) >= max_tokens:
                return details
    return details


def parallel_rank(cohort, features, unit, cross_script, weight, control, seed):
    references = [(i, r) for i, r in enumerate(cohort.train) if reviewed_parallel(r, unit)]
    queries = [(i, r) for i, r in enumerate(cohort.val) if reviewed_parallel(r, unit)]
    if not references or not queries:
        raise BlockedData("No independently reviewed parallel assertions in both partitions")
    ref_indices, ref_rows = zip(*references)
    vectors = features[0][list(ref_indices)].copy()
    keys = [r["parallel_id"] for r in ref_rows]
    if control == "shuffle":
        permutation = shuffled_indices([{"block": r["source"] + "::" + r["script"]} for r in ref_rows], seed, "block")
        keys = [keys[i] for i in permutation]
    buckets = defaultdict(list)
    for i, key in enumerate(keys):
        buckets[key].append(i)
    changed = 0
    if weight:
        original = vectors.copy()
        for i, key in enumerate(keys):
            neighbours = [j for j in buckets[key] if ref_rows[j]["group"] != ref_rows[i]["group"]]
            if neighbours:
                vectors[i] = normalise((original[i] + weight * original[neighbours].mean(axis=0))[None])[0]
                changed += 1
        if not changed and control == "real":
            raise BlockedData("No independent cross-artefact reference edges to aggregate")
    details = []
    for i, row in queries:
        eligible = [j for j, ref in enumerate(ref_rows) if ref["group"] != row["group"] and (not cross_script or ref["script"] != row["script"])]
        if eligible:
            details.extend(ranking(features[1][i:i+1], vectors[eligible], [row], [ref_rows[j] for j in eligible], "parallel_id"))
    if not details or not any(r["supported"] for r in details):
        raise BlockedData("No held-out queries with an attested eligible gallery parallel")
    return details, {"reviewed_gallery": len(ref_rows), "reviewed_queries": len(queries), "queries_with_eligible_gallery": len(details), "modified_references": changed, "unlabelled_pairs": "unknown, not asserted negatives", "evaluation": "known-parallel retrieval to reference artefacts; not unseen-relation generalisation"}


def metadata_links(cohort, features, field, weight, control, seed):
    if field not in {"label", "style", "region", "language", "document_type"}:
        raise ValueError("Invalid metadata edge target")
    references = [(i, r) for i, r in enumerate(cohort.train) if r.get(field)]
    queries = [(i, r) for i, r in enumerate(cohort.val) if r.get(field)]
    if len({r[field] for _, r in references}) < 2 or len({r[field] for _, r in queries}) < 2:
        raise BlockedData(f"Need at least two recorded {field} values in both partitions")
    if len({r["group"] for _, r in references}) < 2 or len({r["group"] for _, r in queries}) < 2:
        raise BlockedData("Need independent artefacts in both partitions")
    ref_indices, ref_rows = zip(*references)
    vectors = features[0][list(ref_indices)].copy()
    keys = [r["group"] for r in ref_rows]
    if control == "shuffle":
        permutation = shuffled_indices([{"block": r["source"] + "::" + r["script"]} for r in ref_rows], seed, "block")
        keys = [keys[i] for i in permutation]
    buckets = defaultdict(list)
    for i, key in enumerate(keys):
        buckets[key].append(i)
    modified = 0
    if weight:
        original = vectors.copy()
        for members in buckets.values():
            if len(members) < 2:
                continue
            total = original[members].sum(axis=0)
            for i in members:
                vectors[i] = normalise((original[i] + weight * (total - original[i]) / (len(members) - 1))[None])[0]
                modified += 1
        if not modified:
            raise BlockedData("No multi-occurrence reference artefacts")
    qi, qr = zip(*queries)
    details = ranking(features[1][list(qi)], vectors, [{**r, "label": r[field]} for r in qr], ref_rows, field)
    if not any(r["supported"] for r in details):
        raise BlockedData("No known target edge in reference vocabulary")
    return details, {"target_relation": field, "modified_references": modified, "query_edges": len(queries), "graph_relation": "training-only part_of artefact membership", "caution": "Recorded metadata retrieval, not inferred historical transmission. No validation annotations supplied as model features."}


def make_plan(config, priorities, views):
    seeds = config.get("seeds", [17, 41, 83])
    unit = config.get("unit", "occurrence")
    jobs = []
    def add(priority, family, **args):
        jobs.append({"id": f"ctx-{len(jobs)+1:05d}", "priority": priority, "family": family, **args})
    if 4 in priorities:
        for name, band in product(views, (100, 200, 500)):
            add(4, "chronology", view=name, band=band, seed=seeds[0])
    if 5 in priorities:
        modes = ("chars", "words")
        methods = ("ridge", "cca", "infonce", "sigmoid") if config.get("deep") else ("ridge", "cca")
        for name, mode, method, seed, control in product(views, modes, methods, seeds, ("real", "shuffle", "group_shuffle")):
            add(5, "alignment", view=name, text_mode=mode, method=method, control=control, seed=seed)
        for name, mode in product(views, modes):
            add(5, "geometry", view=name, text_mode=mode, seed=seeds[0])
    if 6 in priorities:
        for mode in ("causal", "masked"):
            add(6, "text_sequence" if unit == "passage" else "occurrence_sequence", mode=mode, radius=0, method="unigram", control="real", seed=seeds[0])
            for radius, seed, control in product((1, 2, 4), seeds, ("real", "shuffle")):
                add(6, "text_sequence" if unit == "passage" else "occurrence_sequence", mode=mode, radius=radius, method="ngram", control=control, seed=seed)
        if unit == "occurrence":
            for name, mode, radius, seed, control in product(views, ("causal", "masked"), (1, 2), seeds, ("real", "shuffle")):
                add(6, "visual_neighbour", view=name, mode=mode, radius=radius, control=control, seed=seed)
    if 7 in priorities:
        for name in views:
            add(7, "parallel", view=name, cross_script=True, weight=0., control="real", seed=seeds[0])
    if 8 in priorities:
        for name in views:
            for field in ("label", "style", "region", "language", "document_type"):
                add(8, "metadata_graph", view=name, field=field, weight=0., control="real", seed=seeds[0])
                for control in ("real", "shuffle"):
                    add(8, "metadata_graph", view=name, field=field, weight=.25, control=control, seed=seeds[0])
            add(8, "parallel", view=name, cross_script=False, weight=0., control="real", seed=seeds[0])
            for weight, seed, control in product((.25, 1.), seeds, ("real", "shuffle")):
                add(8, "parallel", view=name, cross_script=False, weight=weight, control=control, seed=seed)
    return jobs


def execute(config, job, output):
    from ..data import write_rows

    family, seed = job["family"], job["seed"]
    subset = "linked" if family in ("alignment", "geometry") else "sequence" if family in ("occurrence_sequence", "visual_neighbour") else "all"
    try:
        cohort = Cohort.create(config, subset=subset)
    except ValueError as error:
        if str(error).startswith("No eligible rows"):
            raise BlockedData(str(error)) from error
        raise
    unit = config.get("unit", "occurrence")
    metrics, diagnostics = {}, {}
    if family == "chronology":
        if len({r["group"] for r in cohort.val if known_date(r) is not None}) < 4:
            raise BlockedData("Fewer than four held-out artefacts with reviewed production-date intervals")
        diagnostics, details = chronology(cohort.val, view(config, cohort, job["view"])[1], job["band"], seed, config.get("permutations", 200))
        write_rows(output / "artefact_pairs.csv", details)
    elif family in ("alignment", "geometry"):
        if len(cohort.train) < 4 or len(cohort.val) < 4 or len({r["text"] for r in cohort.train}) < 2:
            raise BlockedData("Insufficient linked and diverse transcription data")
        params = {**job, "views": [job["view"]]}
        if family == "alignment":
            if job["control"] == "group_shuffle" and not any(v >= 2 for v in Counter(r["group"] for r in cohort.train).values()):
                raise BlockedData("No within-manuscript permutation possible")
            predictions = alignment(config, cohort, params)
            for name, rows in predictions.items():
                if name.endswith("_parallel"):
                    # Review-gated parallel evaluation is performed separately by P7/P8.
                    continue
                metrics[name] = summary(rows, seed)
                write_rows(output / (name + ".csv"), rows)
        else:
            groups = defaultdict(set)
            for row in cohort.val:
                groups[row["source"]].add(row["group"])
            if not any(len(v) > 1 for v in groups.values()):
                raise BlockedData("No cross-artefact validation pairs within a source")
            diagnostics = geometry(config, cohort, params)
    elif family == "text_sequence":
        rows = text_sequence(cohort, job["mode"], job["radius"], job["control"], seed)
        metrics["transcription_codepoint_" + job["mode"]] = summary(rows, seed)
        write_rows(output / "codepoints.csv", rows)
        diagnostics = {"unit": "Unicode codepoint in a line transcription, not an image-aligned glyph", "target_image_used": False}
    elif family in ("occurrence_sequence", "visual_neighbour"):
        if len({r["label"] for r in cohort.train}) < 2:
            raise BlockedData("Fewer than two known training sign classes")
        if job["radius"]:
            for partition in (cohort.train, cohort.val):
                positions = {(r["sequence_id"], int(r["position"])) for r in partition}
                if not any((seq, pos - 1) in positions for seq, pos in positions):
                    raise BlockedData("No adjacent verified sequence positions in a development partition")
        params = {**job, "family": "sequence" if family == "occurrence_sequence" else family, "visual_weight": 0., "text_weight": 0.}
        if "view" in job:
            params["views"] = [job["view"]]
        result = dispatch(config, cohort, params, output)
        metrics, diagnostics = result["metrics"], result["diagnostics"]
    elif family == "metadata_graph":
        if any(len({r.get(job["field"]) for r in part if r.get(job["field"])}) < 2 for part in (cohort.train, cohort.val)):
            raise BlockedData("Insufficient recorded target-edge classes")
        rows, diagnostics = metadata_links(cohort, view(config, cohort, job["view"]), job["field"], job["weight"], job["control"], seed)
        metrics["metadata_edge_retrieval"] = summary(rows, seed)
        write_rows(output / "metadata_candidates.csv", rows)
    elif family == "parallel":
        if not any(reviewed_parallel(r, unit) for r in cohort.train) or not any(reviewed_parallel(r, unit) for r in cohort.val):
            raise BlockedData("Reviewed parallel assertions missing; supply evidence sidecar")
        rows, diagnostics = parallel_rank(cohort, view(config, cohort, job["view"]), unit, job["cross_script"], job["weight"], job["control"], seed)
        metrics["reviewed_parallel_retrieval"] = summary(rows, seed)
        write_rows(output / "parallel_candidates.csv", rows)
    else:
        raise ValueError(f"Unknown phase-two family: {family}")
    write_rows(output / "cohort.csv", [{"id": r["id"], "group": r["group"], "partition": part, "sha256": r["sha256"]} for part, rs in (("train", cohort.train), ("validation", cohort.val)) for r in rs])
    return {"metrics": metrics, "diagnostics": diagnostics}
