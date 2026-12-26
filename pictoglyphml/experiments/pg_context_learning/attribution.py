"""P34. Predict catalogue date and locality from inscriptions without showing either target."""
import hashlib
import json
import re
from collections import Counter
from statistics import fmean

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..pg_contextual_research.comparisons import split, write_records

SEED = 3417
EPOCHS = 45
METHODS = ("prior", "text", "material", "text_material", "shuffled_material", "shuffled_targets")


def _interval(row):
    """Map 1 BCE to coordinate 0 and 1 CE to 1. Endpoints at year zero are ambiguous."""
    a, b = row["date_min"], row["date_max"]
    if type(a) is not int or type(b) is not int or not a or not b or b < a:
        return None
    return a + int(a < 0), b + int(b < 0)


def _year(position):
    year = round(position)
    return year - int(year <= 0)


def _grams(sequences):
    for seq in sequences:
        for width in (1, 2, 3):
            for i in range(len(seq) - width + 1):
                yield "".join(seq[i:i + width])


MATERIAL = re.compile(r"\b(marble|limestone|calcarenite|sandstone|volcanic|tuff|basalt|stone|ceramic|clay|terracotta|"
                      r"lead|bronze|metal|iron|plaster|mortar|wood|glass|marmo|calcare|pietra)\b")


def _material(row):
    """Discard free-text provenance, e.g. 'grey limestone, likely calcare di Taormina'."""
    match = MATERIAL.search(row["material"].casefold())
    if not match:
        return ""
    token = match[1]
    return {"marmo": "marble", "calcare": "limestone", "pietra": "stone", "clay": "ceramic",
            "terracotta": "ceramic", "basalt": "volcanic"}.get(token, token)


def _features(train, val):
    vectorizer = TfidfVectorizer(analyzer=_grams, max_features=2048, sublinear_tf=True, dtype=np.float32)
    x = vectorizer.fit_transform([r["sequences"] for r in train])
    q = vectorizer.transform([r["sequences"] for r in val])
    text = np.concatenate([x.toarray(), q.toarray()])
    keys = sorted(set(map(_material, train)) - {""})
    index = {k: i for i, k in enumerate(keys)}
    context = np.zeros((len(text), max(len(keys), 1)), "f")
    for i, row in enumerate(train + val):
        key = _material(row)
        if key in index:
            context[i, index[key]] = 1.
    return text, context


def _fit(text, material, dates, places, method, device):
    import torch
    from torch import nn

    n = len(dates)
    rng = np.random.default_rng(SEED)
    if method == "shuffled_material":
        material = np.concatenate([rng.permutation(material[:n]), rng.permutation(material[n:])])
    if method == "shuffled_targets":
        order = rng.permutation(n)
        places, dates = places[order], dates[order]
    if method == "text":
        material = np.zeros_like(material)
    if method == "material":
        text = np.zeros_like(text)
    features = torch.as_tensor(np.concatenate([text, material], axis=1), device=device)
    observed = np.isfinite(dates)
    median = float(np.median(dates[observed])) if observed.any() else 0.
    date_ids = torch.as_tensor(observed, device=device)
    location_ids = torch.as_tensor(places >= 0, device=device)
    years = torch.as_tensor((dates[observed] - median) / 200., dtype=torch.float32, device=device)
    regions = torch.as_tensor(places[places >= 0], device=device)
    width = int(places.max()) + 1
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(features.shape[1], 64), nn.GELU(), nn.Linear(64, width + 1)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.007)
    for _ in range(EPOCHS):
        values = net(features[:n])
        losses = []
        if len(years):
            losses.append(nn.functional.smooth_l1_loss(values[date_ids, 0], years))
        if width:
            losses.append(nn.functional.cross_entropy(values[location_ids, 1:], regions))
        opt.zero_grad(set_to_none=True)
        sum(losses).backward()
        opt.step()
    with torch.inference_mode():
        predictions = net(features[n:]).cpu().numpy()
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite P34 outputs")
    return median + 200. * predictions[:, 0], predictions[:, 1:]


def _at_k(scores, target, k):
    if target < 0:
        return 0.
    ahead = int((scores > scores[target]).sum())
    ties = int((scores == scores[target]).sum())
    return max(0., min(1., (k - ahead) / ties))


def _fingerprint(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def run(name, train, val, device, output):
    a, b = split(train + val)
    if not train or not val or a != train or b != val or any(not r["ordered"] for r in train + val):
        raise ValueError("P34 needs distinct ordered training and validation groups")
    if {seq for r in train for seq in r.get("sequence_ids", [])} & {seq for r in val for seq in r.get("sequence_ids", [])}:
        raise ValueError("Edition crosses P34 partitions")
    train = [r for r in train if _interval(r) or r["region"]]
    keys = sorted({r["region"] for r in train if r["region"]})
    mapping = {k: i for i, k in enumerate(keys)}
    dates = np.array([np.mean(_interval(r)) if _interval(r) else np.nan for r in train])
    places = np.array([mapping.get(r["region"], -1) for r in train], dtype=int)
    tasks = {}
    rows, details = [], []
    for key, train_n, metrics in [
            ("date", int(np.isfinite(dates).sum()), ("interval_mae_years", "midpoint_mae_years", "inside_interval")),
            ("place", int((places >= 0).sum()), ("top1", "top3", "balanced_accuracy"))]:
        idx = [i for i, r in enumerate(val) if (_interval(r) if key == "date" else r["region"])]
        truth = [(val[i]["group"], _interval(val[i]) if key == "date" else val[i]["region"]) for i in idx]
        info = dict(dataset=f"{name}-{key}", n=len(idx), train_n=train_n, eval_sha256=_fingerprint(truth))
        enough = len(set(dates[np.isfinite(dates)])) >= 2 if key == "date" else len(keys) >= 2
        if not idx or not enough:
            for method in METHODS:
                for metric in metrics:
                    rows.append(dict(info, method=method, metric=metric, status="BLOCKED_DATA", value=None,
                                     reason="Need distinct training targets and at least one labelled validation group"))
        else:
            tasks[key] = (idx, info)
    if not tasks:
        return rows
    text, material = _features(train, val)
    for idx, info in tasks.values():
        info.update(material_classes=int(material[:len(train)].any(axis=0).sum()),
                    material_covered=int(material[len(train):][idx].any(axis=1).sum()))
    counts = np.bincount(places[places >= 0])
    centre = np.nanmedian(dates) if np.isfinite(dates).any() else 0.
    for method in METHODS:
        if method == "prior":
            predicted = np.full(len(val), centre)
            scores = np.tile(counts, (len(val), 1))
        else:
            predicted, scores = _fit(text, material, dates, places, method, device)
        if "date" in tasks:
            idx, info = tasks["date"]
            offsets, midpoint = [], []
            for i in idx:
                r = val[i]
                lo, hi = _interval(r)
                y = round(float(predicted[i]))
                offsets.append(max(lo - y, 0, y - hi))
                midpoint.append(abs(y - (lo + hi) / 2))
                details.append(dict(group=r["group"], task="date", method=method, date_min=r["date_min"],
                                    date_max=r["date_max"], predicted_year=_year(y), error_years=offsets[-1]))
            for metric, value in [("interval_mae_years", fmean(offsets)), ("midpoint_mae_years", fmean(midpoint)),
                                  ("inside_interval", fmean(x == 0 for x in offsets))]:
                rows.append(dict(info, method=method, metric=metric, value=value))
        if "place" in tasks:
            idx, info = tasks["place"]
            by_label, totals = Counter(), Counter()
            top3 = []
            for i in idx:
                r = val[i]
                label = r["region"]
                j = mapping.get(label, -1)
                credit = _at_k(scores[i], j, 1)
                by_label[label] += credit
                totals[label] += 1
                top3.append(_at_k(scores[i], j, 3))
                details.append(dict(group=r["group"], task="place", method=method, recorded=label, supported=j >= 0,
                                    leading_labels=[keys[k] for k in np.flatnonzero(scores[i] == scores[i].max())],
                                    top1=credit, top3=top3[-1]))
            for metric, value in [("top1", sum(by_label.values()) / len(idx)), ("top3", fmean(top3)),
                                  ("balanced_accuracy", fmean(by_label[k] / totals[k] for k in totals))]:
                rows.append(dict(info, method=method, metric=metric, value=value,
                                 unsupported=sum(totals[k] for k in totals.keys() - mapping.keys())))
    write_records(output / f"{name}-attribution.jsonl", details)
    return rows
