"""P64. Predict held catalogue fields from signs on other parent objects."""
import json
import re
from collections import Counter, defaultdict
from zipfile import ZipFile

import numpy as np

from ..pg_context_learning.attribution import _interval, _material
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from .aegean import sigla_docs

FIELDS = ("site", "period", "object", "material", "motif")
MISSING = {"", "-", "unknown", "uncertain", "?", "n/a", "none"}


def _single(records, field):
    values = {str(row.get(field) or "").strip().casefold() for row in records}
    if len(values) == 1:
        value = values.pop()
        if value not in MISSING and "?" not in value:
            return value


def _aegean(records, a):
    period = _single(records, "period" if a else "chronology")
    if period and not re.fullmatch(r"(?:lm|mm|lh) [iv]+[ab]?[12]?", period):
        period = None
    site = _single(records, "site")
    return dict(site=site.removeprefix("vases - ") if site else None, period=period,
                object=_single(records, "typology" if a else "support"))


def _classical(row):
    dates = _interval(row)
    period = None
    if dates:
        lo, hi = ((v - 1) // 200 for v in dates)
        if lo == hi:
            period = f"{-200*lo}–{-200*(lo+1)+1} BCE" if lo < 0 else f"{lo*200+1}–{(lo+1)*200} CE"
    site = _single([row], "region")
    return dict(site=None if site in {"sicily", "sicilia", "malta"} else site,
                period=period, material=_material(row) or None)


def _motifs(cache):
    with ZipFile(cache / "cisi.zip") as z:
        for path in z.namelist():
            match = re.fullmatch(r"[^/]+/corpus/[^/]+/(m[0-9]+)\.json", path)
            if match:
                motif = _single(json.loads(z.read(path)), "description")
                if motif and re.fullmatch("unicorn (i|ii|iii|iv|v) seal", motif):
                    yield "indus:" + match[1], motif


def attach(data):
    cache = data["cache"]
    a = sigla_docs(cache)
    b = defaultdict(list)
    for doc in json.loads((cache / "damos-corpus.json").read_bytes())["documents"]:
        b["linear-b:" + str(doc["trismegistos"])].append(doc)
    for name, source in (("linear-a", a), ("linear-b", b)):
        for row in data[name]:
            group = row["group"]
            if not source.get(group):
                raise ValueError("Unmatched Aegean parent")
            row["meta"] = _aegean(source[group], name == "linear-a")
    motifs = dict(_motifs(cache))
    for row in data["indus"]:
        row["meta"] = dict(motif=motifs.get(row["group"]))
    for name in ("lire", "sicily-greek"):
        for row in data.get(name, []):
            row["meta"] = _classical(row)


def _features(row):
    features = Counter((s,) for s in row["tokens"])
    for run in row["sequences"]:
        features.update(zip(run, run[1:]))
    return features


def _similarities(train, held, device):
    import torch
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfTransformer

    vectorizer = DictVectorizer(sort=False)
    model = TfidfTransformer(sublinear_tf=True)
    base = model.fit_transform(vectorizer.fit_transform(map(_features, train)))
    queries = model.transform(vectorizer.transform(map(_features, held)))
    if device == "cpu":
        return (queries @ base.T).toarray()
    if base.shape[1] * (len(train) + len(held)) > 50_000_000:
        return (queries @ base.T).toarray()
    x, y = (torch.as_tensor(matrix.toarray(), device=device) for matrix in (base, queries))
    return (y @ x.T).cpu().numpy()


def _votes(similarity, labels):
    names = sorted(set(labels))
    flags = np.array([[label == k for k in names] for label in labels], dtype=float)
    # Class means prevent a large archive from winning purely through its group count.
    profile = similarity @ (flags / flags.sum(0))
    prior = np.broadcast_to(flags.sum(0), profile.shape)
    shuffled = similarity @ (np.random.default_rng(6417).permutation(flags) / flags.sum(0))
    return names, dict(profile=profile, shuffled=shuffled, prior=prior)


def _panel(name, train, val, field, device, leave_site=False):
    dataset = name + "-" + field + ("-new-site" if leave_site else "")
    train, held = [[r for r in part if r["meta"].get(field) and (not leave_site or r["meta"].get("site"))]
                   for part in (train, val)]
    target = [r["meta"][field] for r in held]
    common = dict(dataset=dataset, train_n=len(train), n=len(held),
                  eval_sha256=fingerprint([repr((r["group"], r["sequences"], r["meta"])) for r in held]))
    audit = dict(**common, support=dict(Counter(target)), predictions=[])
    label_counts = Counter(target)
    methods = ("profile", "shuffled", "prior")
    scores = {k: np.zeros(len(held)) for k in methods}
    by_site = defaultdict(list)
    for i, row in enumerate(held):
        by_site[row["meta"]["site"] if leave_site else None].append(i)
    eligible = 0
    for site, ids in by_site.items():
        subset = [r for r in train if not leave_site or r["meta"]["site"] != site]
        labels = [r["meta"][field] for r in subset]
        if len(set(labels)) < 2:
            continue
        eligible += 1
        sims = _similarities(subset, [held[i] for i in ids], device)
        names, predictions = _votes(sims, labels)
        for j, i in enumerate(ids):
            decisions = {}
            for method, matrix in predictions.items():
                row = matrix[j]
                options = [names[k] for k in np.flatnonzero(row >= row.max()-1e-12)] if row.max() > 0 else []
                scores[method][i] = 1/len(options) if target[i] in options else 0.
                decisions[method] = options
            audit["predictions"].append(dict(group=held[i]["group"], held_site=site, actual=target[i],
                                              fit_n=len(subset), winners=decisions))
    audit["unsupported_folds_n"] = len(held) - len(audit["predictions"])
    reason = None
    if len(label_counts) < 2 or eligible < (2 if leave_site else 1):
        reason = "Insufficient distinct catalogue labels or independent sites for this comparison"
        audit["reason"] = reason
    weights = np.array([1/label_counts[k] for k in target])
    rows = []
    for method in methods:
        for metric in ("balanced_accuracy", "top1"):
            row = dict(common, method=method, metric=metric)
            if reason:
                row.update(status="BLOCKED_DATA", reason=reason, value=None)
            else:
                row["value"] = float(np.average(scores[method], weights=weights if metric=="balanced_accuracy" else None))
            rows.append(row)
    return rows, audit


def p64(name, train, val, device, stage, cache):
    fields = {"indus": ("motif",), "linear-a": ("site","period","object"), "linear-b": ("site","period","object")}
    rows, audit = [], {}
    for field in fields.get(name, ("site","period","material")):
        for unseen in ([False, True] if field in ("period", "object", "material") else [False]):
            panel, details = _panel(name, train, val, field, device, unseen)
            rows.extend(panel)
            audit[details["dataset"]] = details
    json_write(stage / (name + "-attribution.json"), audit)
    return rows
