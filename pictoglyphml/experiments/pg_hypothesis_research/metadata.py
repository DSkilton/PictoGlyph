"""P81. Learn a metadata subset on other training objects before revealing any held labels."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from ..pg_context_learning.study import cohort
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_semantic_discovery import evidence, structure

PANELS = {"linear-a": ("site", "period", "findspot"), "sicily-greek": ("site", "period", "material")}


def _greek(rows):
    for r in rows:
        for line, seq in enumerate(r["sequences"]):
            for i, char in enumerate(seq):
                features = {key: value for key, value in r["meta"].items() if value}
                features.update(slot="start" if i == 0 else "end" if i+1 == len(seq) else "inside", length=min(6, len(seq)))
                if i:
                    features["previous"] = seq[i-1]
                if i+1 < len(seq):
                    features["following"] = seq[i+1]
                yield dict(group=r["group"], document=r["group"], line=line, row=i, target=char, features=features)


def _design(train, query, fields, device, shuffle):
    import torch

    if {q["group"] for q in query} & {q["group"] for q in train}:
        raise ValueError("Shared metadata parent")
    vocabulary = {s: i for i, s in enumerate(sorted({q["target"] for q in train}))}
    hist = defaultdict(lambda: np.zeros(len(vocabulary)))
    base = np.zeros(len(vocabulary))
    profiles = defaultdict(lambda: defaultdict(set))
    for q in train:
        for field in fields:
            profiles[q["group"]][field].add(q["features"].get(field))
    donors = dict(zip(profiles, np.random.default_rng(8101).permutation(list(profiles))))
    for q, w in zip(train, evidence._weights(train)):
        idx = vocabulary[q["target"]]
        base[idx] += w
        for key in evidence.BASE + fields:
            v = q["features"].get(key)
            if shuffle and key in fields:
                values = profiles[donors[q["group"]]][key]
                v = next(iter(values)) if len(values) == 1 else None
            if v is not None:
                hist[key, v][idx] += w
    prior = torch.as_tensor(base / base.sum(), device=device)
    baseline = prior.log().expand(len(query), -1)
    signals = {}
    for key in evidence.BASE + fields:
        levels = {}
        lookup = [levels.setdefault(q["features"].get(key), len(levels)) for q in query]
        counts = torch.as_tensor(np.stack([hist[key, v] for v in levels]), device=device)
        conditional = (counts + 2 * prior) / (counts.sum(1, keepdim=True) + 2)
        votes = (.5 * (conditional / prior).log())[torch.as_tensor(lookup, device=device)]
        if key in fields:
            signals[key] = votes
        else:
            baseline = baseline + votes
    return vocabulary, baseline, signals


def _credits(train, query, fields, choices, device, shuffle=False):
    import torch

    vocab, base, terms = _design(train, query, fields, device, shuffle)
    ids = torch.tensor([vocab.get(q["target"], -1) for q in query], device=device)
    index = torch.arange(len(ids), device=device)
    values = {}
    for key, chosen in choices.items():
        scores = sum((terms[k] for k in chosen), base)
        correct = scores[index, ids]
        winners = scores.max(1).values
        ties = ((scores - winners[:, None]).abs() <= 1e-10).sum(1)
        credit = ((ids >= 0) & ((correct - winners).abs() <= 1e-10)).double() / ties
        values[key] = credit.cpu().numpy()
    return values, int((ids < 0).sum())


def _select(train, fields, device, shuffle=False):
    parents = sorted({q["group"] for q in train}, key=lambda g: fingerprint(["P81", g]))
    if len(parents) < 6:
        raise ValueError("Need six calibration parents")
    splits = {group: i % 3 for i, group in enumerate(parents)}
    choices = {"+".join(s) or "base": s for n in range(len(fields)+1) for s in combinations(fields, n)}
    totals = Counter()
    for fold in range(3):
        fit = [q for q in train if splits[q["group"]] != fold]
        dev = [q for q in train if splits[q["group"]] == fold]
        scores, _ = _credits(fit, dev, fields, choices, device, shuffle)
        weights = evidence._weights(dev)
        totals.update({key: float(np.dot(weights, values)) for key, values in scores.items()})
    means = {k:round(totals[k] / len(parents), 12) for k in choices}
    return dict(selected=choices[max(means, key=means.get)], scores=means, folds=splits)


def _panel(name, train, held, fields, device, stage):
    path = stage / f"p81-{name}.json"
    common = dict(dataset=name+"-metadata", n=len(held), train_n=len(train), eval_sha256=fingerprint(map(repr, held)))
    choices = dict(base=(), all_fields=fields, learned=(), shuffled=())
    choices.update({f"only_{k}":(k,) for k in fields})
    methods = [(k, metric) for k in choices for metric in ("top1", "equal_group_top1")]
    if len({q["group"] for q in train}) < 6 or len({q["group"] for q in held}) < 2:
        reason = "Need six training objects and two validation objects"
        json_write(path, dict(reason=reason, observations=[]))
        return [dict(common, method=k, metric=m, value=None, status="BLOCKED_DATA", reason=reason) for k,m in methods]
    fit = _select(train, fields, device)
    null = _select(train, fields, device, True)
    choices["learned"] = fit["selected"]
    choices["shuffled"] = null["selected"]
    values, unseen = _credits(train, held, fields, {k:v for k,v in choices.items() if k != "shuffled"}, device)
    values.update(_credits(train, held, fields, {"shuffled": null["selected"]}, device, True)[0])
    weights = evidence._weights(held)
    groups = defaultdict(list)
    for i, q in enumerate(held):
        groups[q["group"]].append(i)
    audit, observations = [], []
    for group, idx in groups.items():
        means = {k:float(v[idx].mean()) for k,v in values.items()}
        audit.append(dict(group=group, n=len(idx), scores=means))
        delta = means["learned"] - means["base"]
        relation = "inconclusive" if abs(delta) <= 1e-10 else ("supports" if delta > 0 else "challenges")
        fields_used = ", ".join(fit["selected"]) or "No extra fields selected"
        observations.append(dict(subject=name+" metadata", claim="Selected fields improve first-choice recovery",
                                 relation=relation, group=group,
                                 detail=f"{fields_used} · {delta*100:+.2f} pp over {len(idx)} queries",
                                 alternative="Catalogue or genre differences can also change local sign frequencies."))
    variation = {k:dict(values=len({q["features"][k] for q in held if k in q["features"]}),
                        observed=sum(k in q["features"] for q in held)) for k in fields}
    contrasts = {k:evidence._interval(held, values["learned"] - values[k]) for k in values if k != "learned"}
    json_write(path, dict(fit=fit, shuffled_fit=null, unsupported=unseen, validation_fields=variation,
                          validation=audit, observations=observations, paired_equal_parent=contrasts))
    rows = []
    for key, metric in methods:
        score = np.average(values[key], weights=None if metric=="top1" else weights)
        row = dict(common, metric=metric, method=key, value=float(score))
        if key == "learned":
            row.update(control="base")
        rows.append(row)
    return rows


def run(data, arm, device, stage):
    rows = []
    for name, fields in PANELS.items():
        parts = cohort(data, name, arm)
        if name == "linear-a":
            tablets = structure.tablets(data["cache"])
            train, held = [list(evidence._cases(part, tablets)) for part in parts]
        else:
            train, held = [list(_greek(part)) for part in parts]
        rows += _panel(name, train, held, fields, device, stage)
    return rows
