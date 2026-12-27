"""P73. Hide the first label of an accounting entry and explain the rankings."""
from collections import Counter, defaultdict

import numpy as np

from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_sign_investigation.aegean import panels
from . import arithmetic, structure

META = ("site", "period", "findspot")
TEXT = ("previous", "following", "qualifier")
MATH = ("amount", "sum", "difference")
LAYOUT = ("slot", "length")
BASE = LAYOUT + TEXT + MATH
ALL = BASE + META
METHODS = {
    "prior": (), "layout": LAYOUT, "text": LAYOUT + TEXT, "numbers": LAYOUT + MATH,
    "metadata": META, "text_numbers": BASE, "combined": ALL, "shuffled_metadata": ALL,
    "without_arithmetic": LAYOUT + TEXT + ("amount",) + META,
    "without_text": LAYOUT + MATH + META,
    **{"without_" + k: tuple(x for x in ALL if x != k) for k in META},
}


def _cases(rows, docs):
    for parent in rows:
        g = parent["group"]
        meta = parent["meta"]
        for doc in docs.get(g, ()):
            codes = {}
            runs = list(arithmetic._runs(doc, codes))
            labels = list(codes)
            spot = (doc.get("findspot") or "").strip().casefold()
            for run in runs:
                if len(run) < 2:
                    continue
                for i, item in enumerate(run):
                    qty = item.amount
                    features = {
                        "slot": "start" if i == 0 else "end" if i == len(run)-1 else "inside",
                        "length": min(len(run), 6),
                        "amount": "fractional" if qty.denominator != 1 else "one" if qty == 1 else "small" if qty < 10 else "large",
                    }
                    if item.qualifier:
                        features["qualifier"] = tuple(labels[k] for k in item.qualifier)
                    if i:
                        features["previous"] = labels[run[i-1].marker]
                    if i+1 < len(run):
                        features["following"] = labels[run[i+1].marker]
                    if i >= 2:
                        features["sum"] = sum(q.amount for q in run[:i]) == qty
                        features["difference"] = run[i-2].amount - run[i-1].amount == qty
                    for field in ("site","period"):
                        if meta.get(field):
                            features[field] = meta[field]
                    if spot and "?" not in spot and spot not in {"unknown", "-", "n/a"} and meta.get("site"):
                        features["findspot"] = (meta["site"], spot)
                    yield dict(group=g, document=doc["id"], row=item.row, target=labels[item.marker], features=features)


def _weights(train):
    counts = Counter(q["group"] for q in train)
    return [1/counts[q["group"]] for q in train]


def _shuffle(train):
    groups = defaultdict(list)
    for q in train:
        groups[q["group"]].append(q)
    profiles = []
    for cases in groups.values():
        profiles.append({field: next(iter(values)) for field in META
                         if len(values := {q["features"].get(field) for q in cases}) == 1 and None not in values})
    order = np.random.default_rng(7317).permutation(len(groups))
    return {g: profiles[i] for g, i in zip(groups, order)}


def _predict(train, held, device):
    import torch

    types = list(dict.fromkeys(q["target"] for q in train))
    lookup = {label: i for i, label in enumerate(types)}
    shuffle = _shuffle(train)
    support = defaultdict(lambda: np.zeros(len(types), dtype=float))
    prior = np.zeros(len(types), dtype=float)
    for q, weight in zip(train, _weights(train)):
        i = lookup[q["target"]]
        prior[i] += weight
        for key, value in q["features"].items():
            support[key, value][i] += weight
        for key, value in shuffle[q["group"]].items():
            support["null_" + key, value][i] += weight
    prior /= prior.sum()
    prior = torch.as_tensor(prior, device=device)
    clues = {}
    for field in ALL + tuple("null_" + k for k in META):
        raw = np.stack([support[field, q["features"].get(field.removeprefix("null_"))] for q in held])
        counts = torch.as_tensor(raw, device=device)
        conditional = (counts + 2 * prior) / (counts.sum(1, keepdim=True) + 2)
        clues[field] = torch.log(conditional / prior)
    baseline = prior.log().expand(len(held), -1)
    scores = {}
    for method, keys in METHODS.items():
        matrix = baseline
        for key in keys:
            field = "null_" + key if key in META and method == "shuffled_metadata" else key
            matrix = matrix + .5 * clues[field]
        scores[method] = matrix.cpu().numpy()
    return types, scores, {key: (.5 * matrix).cpu().numpy() for key, matrix in clues.items() if key in ALL}


def _credit(scores, idx, rank):
    if idx is None:
        return 0.
    cutoff = scores[idx]
    better = (scores > cutoff + 1e-10).sum()
    equal = (np.abs(scores-cutoff) <= 1e-10).sum()
    return float(np.clip((rank-better)/equal, 0, 1))


def _interval(held, delta):
    means = defaultdict(list)
    for q, change in zip(held, delta):
        means[q["group"]].append(change)
    observed = np.array([np.mean(x) for x in means.values()])
    draws = np.random.default_rng(7318).choice(observed, (1000, len(observed)), replace=True).mean(1)
    return dict(groups=len(observed), gain=float(observed.mean()), interval95=np.quantile(draws, [.025,.975]).tolist())


def evaluate(train, held, device, stage):
    dataset = "linear-a-hidden-label"
    common = dict(dataset=dataset, train_n=len(train), n=len(held), eval_sha256=fingerprint(map(repr, held)))
    path = stage / "p73-linear-a-evidence.json"
    metrics = ("top1", "top3", "equal_group_top1")
    if len({q["target"] for q in train}) < 2 or any(len({q["group"] for q in rows}) < 2 for rows in (train, held)):
        reason = "Need two training labels and two tablets per split"
        json_write(path, dict(reason=reason))
        return [dict(common, metric=k, method=m, value=None, status="BLOCKED_DATA", reason=reason) for m in METHODS for k in metrics]
    if {x["group"] for x in train} & {x["group"] for x in held}:
        raise ValueError("Shared evidence group")
    types, scores, clues = _predict(train, held, device)
    ids = {t: i for i, t in enumerate(types)}
    answers = [ids.get(q["target"]) for q in held]
    rows, top1 = [], {}
    for method, matrix in scores.items():
        one, three = [np.array([_credit(r, idx, k) for r, idx in zip(matrix, answers)]) for k in (1,3)]
        top1[method] = one
        for key, value in zip(metrics, (one.mean(), three.mean(), np.average(one, weights=_weights(held)))):
            rows.append(dict(common, method=method, metric=key, value=float(value)))
    predictions = []
    for i, q in enumerate(held):
        linear = scores["combined"][i]
        candidates = []
        for j in np.flatnonzero(linear >= np.sort(linear)[-min(3, len(types))]-1e-10):
            contributions = {k:float(v[i,j]) for k,v in clues.items() if abs(v[i,j]) > 1e-12}
            candidates.append(dict(label=types[j], score=float(linear[j]), log_prior=float(scores["prior"][i,j]),
                                   terms=contributions))
        candidates.sort(key=lambda x: -x["score"])
        predictions.append(dict(q, seen=answers[i] is not None, candidates=candidates,
                                credits={k:float(v[i]) for k,v in top1.items()}))
    contrasts = {m:_interval(held, top1["combined"]-top1[m]) for m in METHODS if m != "combined"}
    metadata = {}
    for split, part in (("training", train), ("validation", held)):
        metadata[split] = {k: dict(Counter(str(q["features"][k]) for q in part if k in q["features"])) for k in META}
    json_write(path, dict(validation=predictions, training_labels=len(types), unsupported=answers.count(None),
                          paired_equal_group=contrasts, metadata=metadata))
    return rows


def run(data, arm, device, stage):
    docs = structure.tablets(data["cache"])
    a, b = panels(data, "linear-a", arm)
    return evaluate(list(_cases(a, docs)), list(_cases(b, docs)), device, stage)
