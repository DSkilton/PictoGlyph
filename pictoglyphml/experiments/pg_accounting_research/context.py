"""P88–P89. Forecast numerical conventions on different Linear A tablets."""
from collections import Counter, defaultdict
import re

import numpy as np

from ..pg_context_learning.study import cohort
from ..pg_extended_research.common import json_write
from ..pg_hypothesis_research import ledger
from ..pg_semantic_discovery import arithmetic, structure

MARKERS = frozenset(("CYP", "GRA", "OLE", "OLIV", "VIN"))
TARGETS = {"fractions": "a non-integer amount", "tens": "an amount of at least ten",
           "ku-ro": "an exact KU-RO prefix sum"}
DRAWS = 99
SEED = 8819


def _scribe(docs, site):
    names = {d.get("scribe") for d in docs}
    if len(names) == 1:
        value = names.pop()
        if value and re.fullmatch(re.escape(site) + r" Scribe [0-9]+", value):
            return value
    return None


def _cases(rows, docs, feature, target):
    if target == "ku-ro":
        for check in ledger._totals(rows, docs)["checks"]:
            group = check["group"]
            site = group.split(":")[1].split()[0]
            rule = check["rules"]["prefix"]
            yield dict(group=group, document=check["document"], row=check["row"], site=site,
                       cue=_scribe(docs[group], site), amount=check["observed"], y=int(rule["exact"]),
                       expected=rule["expected"], difference=rule["difference"])
        return
    for parent in rows:
        group = parent["group"]
        site = group.split(":")[1].split()[0]
        faces = docs.get(group, [])
        hand = _scribe(faces, site)
        for doc in faces:
            for pos, line in enumerate(doc["lines"], 1):
                entry = arithmetic._entry(line, pos, {})
                if entry is None:
                    continue
                labels = line[:1 + len(entry.qualifier)]
                if ledger.SUM in labels or ledger.GRAND in labels:
                    continue
                cue = hand
                if feature == "marker":
                    if labels[-1] not in MARKERS or any(MARKERS.intersection(re.split("[-+]", x)) for x in labels[:-1]):
                        continue
                    cue = labels[-1]
                event = entry.amount >= 10 if target == "tens" else entry.amount.denominator != 1
                yield dict(group=group, document=doc["id"], row=pos, site=site, cue=cue,
                           labels=labels, amount=str(entry.amount), y=int(event))


def _shuffles(train, feature):
    groups = defaultdict(list)
    for index, case in enumerate(train):
        if case["cue"]:
            groups[case["group"]].append(index)
    strata = defaultdict(list)
    for indices in groups.values():
        size = len(indices) if feature == "marker" else 1
        strata[train[indices[0]]["site"], size].append(indices)
    rng = np.random.default_rng(SEED)
    original = [c["cue"] for c in train]
    yield original
    for _ in range(DRAWS):
        labels = original.copy()
        for blocks in strata.values():
            for dest, source in zip(blocks, rng.permutation(len(blocks))):
                src = blocks[source]
                for i, index in enumerate(dest):
                    labels[index] = original[src[i if feature == "marker" else 0]]
        yield labels


def _weights(cases):
    sizes = Counter(x["group"] for x in cases)
    return [1 / sizes[x["group"]] for x in cases]


def _predict(train, queries, feature, device):
    import torch

    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float64, device=device)

    y, w = tensor([x["y"] for x in train]), tensor(_weights(train))
    overall = (w @ y) / w.sum()
    keys = list(dict.fromkeys((x["site"], x["cue"]) for x in queries))
    indices = [keys.index((x["site"], x["cue"])) for x in queries]
    within = tensor([[site == x["site"] for x in train] for site, _ in keys])
    baseline = (within @ (y * w) + 2 * overall) / (within @ w + 2)
    codes = {v: i for i, v in enumerate(sorted({x["cue"] for x in train if x["cue"]}))}
    labels = tensor([[codes.get(v, -1) for v in draw] for draw in _shuffles(train, feature)])
    wanted = tensor([codes.get(v, -2) for _, v in keys])
    matches = (labels[:, None, :] == wanted[None, :, None]) * within
    parents = sorted({x["group"] for x in train})
    membership = tensor([[x["group"] == parent for parent in parents] for x in train])
    support = ((matches @ membership) > 0).sum(dim=-1)
    shrink = (matches @ (y * w) + 2 * baseline) / (matches @ w + 2)
    forecasts = torch.where(support >= 2, shrink, baseline)
    counts = support[0, indices].tolist()
    changed = int((labels[1:] != labels[0]).any(dim=1).sum())
    return baseline[indices], forecasts[:, indices], counts, changed


def _notes(cases, feature, target):
    grouped = defaultdict(list)
    for item in cases:
        grouped[item["group"], item["cue"]].append(item)
    for (group, cue), items in grouped.items():
        delta = sum(x["gain"] for x in items) / len(items)
        relation = "inconclusive" if abs(delta) < 1e-12 else "supports" if delta > 0 else "challenges"
        claim = f"The {feature} improves prediction of {TARGETS[target]} over site alone"
        detail = (f"{sum(x['y'] for x in items)} of {len(items)} events on this tablet. "
                  f"Matching training tablets {items[0]['support']}. Mean score change {delta:+.5f}.")
        if items[0]["support"] < 2:
            detail += " Used the site forecast."
        yield dict(subject=cue or "Unattributed hand", claim=claim, detail=detail, group=group,
                   relation=relation, split="validation", alternative="List genre, unit conventions or shared archive practices")


def _panel(stage, phase, feature, target, train, val, device):
    import torch

    name = f"linear-a-{feature}-{target}"
    train_n, val_n = (len({x["group"] for x in cases}) for cases in (train, val))
    scores = dict.fromkeys(("site", feature, "shuffled"))
    reason = None
    audit = dict(feature=feature, target=TARGETS[target], train_tablets=train_n, held_tablets=val_n,
                 training=train, validation=val, observations=[], seed=SEED, draws=DRAWS)
    if min(train_n, val_n) < 2:
        reason = "Need at least two training and two validation tablets"
    else:
        queries = [dict(site=x["site"], cue=x["cue"]) for x in val]
        site, forecasts, counts, changed = _predict(train, queries, feature, device)
        y = torch.tensor([x["y"] for x in val], dtype=torch.float64, device=device)
        weights = torch.tensor(_weights(val), dtype=torch.float64, device=device) / val_n
        skill = 1 - (forecasts - y).square()
        base = 1 - (site - y).square()
        votes = [dict(row, support=n, site_probability=s, probability=p, gain=g)
                 for row, n, s, p, g in zip(val, counts, site.tolist(), forecasts[0].tolist(), (skill[0] - base).tolist())]
        null = (skill[1:] @ weights).tolist()
        used = {x["group"] for x in votes if x["support"] >= 2}
        changed_predictions = int(((forecasts[1:] - forecasts[0]).abs() > 1e-12).any(dim=1).sum())
        audit.update(validation=votes, voting_tablets=len(used), changed_draws=changed, shuffled_scores=null,
                     changed_forecasts=changed_predictions)
        if len(used) < 2:
            reason = "Need at least two validation tablets with a cue on two training tablets at the same site"
        else:
            audit["observations"] = list(_notes(votes, feature, target))
            scores.update(site=float(base @ weights), shuffled=sum(null) / len(null))
            scores[feature] = float(skill[0] @ weights)
    if reason:
        audit["blocked_reason"] = reason
    json_write(stage / f"{phase.lower()}-{target}.json", dict(audit, scores=scores))
    return ledger._metrics(name, "tablet_one_minus_brier", train, val, scores, {feature: "site", "shuffled": "site"}, reason)


def run(phase, data, arm, device, stage):
    feature, targets = {"P88": ("scribe", ("fractions", "ku-ro")), "P89": ("marker", ("fractions", "tens"))}[phase]
    panels = cohort(data, "linear-a", arm)
    seen = set()
    for split, rows in zip(("train", "validation"), panels):
        for row in rows:
            if row["split"] != split or row["group"] in seen:
                raise ValueError("Need distinct training and validation tablets")
            seen.add(row["group"])
    docs = structure.tablets(data["cache"])
    result = []
    for target in targets:
        train, held = [list(_cases(rows, docs, feature, target)) for rows in panels]
        result.extend(_panel(stage, phase, feature, target, train, held, device))
    return result
