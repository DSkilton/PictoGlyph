"""P29. Can context retrieve witnesses with similar sets of scripts or languages?"""

from collections import Counter
from statistics import fmean

from ..pg_translation_keys.graph import load_catalogue


_DATE_RANGES = {
    "Late 6th century BCE": (-600, -501),
    "2nd century BCE": (-200, -101),
    "7th to early 8th century CE": (601, 800),
}
_PLACES = {"Egypt", "Iran", "Malta", "Türkiye"}
_FIELDS = ("place", "date", "genre")
_TARGETS = ("language", "script")


def _date_range(value):
    year, _, era = value.partition(" ")
    if year.isdigit() and int(year) and era in {"BCE", "CE"}:
        point = int(year) * (-1 if era == "BCE" else 1)
        return point, point
    return _DATE_RANGES.get(value)


def _metadata(item):
    place = item["context"].split(", ")[-1]
    kind = item["kind"].lower().removeprefix("parallel ").removeprefix("bilingual ")
    return {"place": place if place in _PLACES else None,
            "date": _date_range(item["date"]),
            "genre": kind.split(" with ")[0] or None}


def _distance(a, b):
    """Bounds on the gap between two dates, allowing no historical year zero."""
    a0, a1, b0, b1 = (year + int(year < 0) for year in (*a, *b))
    return max(0, b0 - a1, a0 - b1), max(abs(a1 - b0), abs(b1 - a0))


def _closest(metadata, query, candidates, fields):
    votes = Counter(dict.fromkeys(candidates, 0))
    for field in fields:
        value = metadata[query][field]
        if field == "date":
            gaps = {c: _distance(value, metadata[c][field]) for c in candidates}
            bound = min(upper for _, upper in gaps.values())
            votes.update(c for c, (lower, _) in gaps.items() if lower <= bound)
        else:
            votes.update(c for c in candidates if metadata[c][field] == value)
    return sorted(c for c, score in votes.items() if score == max(votes.values()))


def _evaluate(metadata, targets, fields, excluded):
    pool = sorted(i for i, m in metadata.items() if all(m[f] is not None for f in fields))
    rows = []
    for query in pool:
        candidates = [c for c in pool if c != query and frozenset((c, query)) not in excluded]
        if not candidates:
            continue
        closest = _closest(metadata, query, candidates, fields)
        row = {"id": query, "neighbours": closest, "n_candidates": len(candidates)}
        for name in _TARGETS:
            a = targets[query][name]
            similarity = {}
            for c in candidates:
                b = targets[c][name]
                similarity[c] = len(a & b) / len(a | b)
            row[name] = {"similarity": fmean(similarity[c] for c in closest),
                         "random_baseline": fmean(similarity.values())}
        rows.append(row)
    return rows


def _summary(rows, name):
    if not rows:
        return {"mean_similarity": None, "random_baseline": None, "gain": None}
    similarity = fmean(row[name]["similarity"] for row in rows)
    baseline = fmean(row[name]["random_baseline"] for row in rows)
    return {"mean_similarity": similarity, "random_baseline": baseline, "gain": similarity - baseline}


def run():
    catalogue = load_catalogue()
    items = [a for a in catalogue["artefacts"] if a["category"] == "translation_key"]
    metadata = {a["id"]: _metadata(a) for a in items}
    targets = {a["id"]: {t: {v[t] for v in a["versions"]} for t in _TARGETS} for a in items}
    if len(metadata) != len(items) or any(not v[t] or not all(v[t]) for v in targets.values() for t in _TARGETS):
        raise ValueError("P29 needs unique witness groups and recorded scripts and languages")
    related = {frozenset(link[k].removeprefix("artefact:") for k in ("from", "to"))
               for link in catalogue["relations"] if link["relation"] == "same_decree_series"}
    results, queries, rosetta = [], {}, {}
    for feature in (*_FIELDS, "combined"):
        fields = _FIELDS if feature == "combined" else (feature,)
        rows = _evaluate(metadata, targets, fields, set())
        sensitivity = _evaluate(metadata, targets, fields, related)
        queries[feature] = {"all": rows, "without_same_series": sensitivity}
        rosetta[feature] = {arm: next((r for r in scores if r["id"] == "rosetta-bm"), None)
                            for arm, scores in queries[feature].items()}
        for name in _TARGETS:
            reduced = _summary(sensitivity, name)
            results.append({
                "evidence": name, "feature": feature, "n_queries": len(rows),
                "n_candidates": rows[0]["n_candidates"] if rows else 0,
                "n_narrowed": sum(len(r["neighbours"]) < r["n_candidates"] for r in rows),
                **_summary(rows, name),
                "without_same_series_gain": reduced["gain"],
                "without_same_series": {**reduced, "n_queries": len(sensitivity)},
            })
    witnesses = []
    for item in items:
        key = item["id"]
        witnesses.append({
            "id": key, "label": item["label"], "kind": item["kind"], "context": item["context"],
            "date": item["date"], "features": metadata[key],
            "languages": sorted(catalogue["languages"][code] for code in targets[key]["language"]),
            "scripts": sorted(catalogue["scripts"][code]["label"] for code in targets[key]["script"]),
            "roles": sorted({v["role"] for v in item["versions"]}),
            "sources": [catalogue["sources"][code] for code in item["sources"]],
        })
    return {
        "status": "COMPLETE" if all(r["n_queries"] for r in results) else "BLOCKED_DATA",
        "scope": "Descriptive leave-one-witness-out retrieval in a curated reference catalogue.",
        "n_witnesses": len(items), "n_comparisons_excluded": len(catalogue["artefacts"]) - len(items),
        "witnesses": witnesses, "results": results, "rosetta": rosetta, "queries": queries,
        "series_pairs": sorted(sorted(pair) for pair in related),
        "method": (
            "Place uses the catalogue country. Genre groups document types as a proxy for cultural context. "
            "Signed years mark BCE as negative. Century descriptions use whole centuries. "
            "A date receives a vote when its minimum possible gap is at most the smallest maximum gap. "
            "Combined retrieval gives one vote per feature on records with all three features. "
            "Each query averages exact-label Jaccard overlap across tied leaders, then receives equal weight. "
            "The baseline averages all eligible alternatives for that query. The sensitivity analysis "
            "excludes links in the same decree series from retrieval and from its baseline."
        ),
        "limitations": (
            "Small, deliberately selected catalogue. Place may describe a findspot. A museum location is excluded. "
            "Broad undated periods are omitted from date retrieval. Feature sets can cover different records. "
            "Summary texts count only for co-attestation. Shared labels cannot establish contact, origins or translations."
        ),
    }
