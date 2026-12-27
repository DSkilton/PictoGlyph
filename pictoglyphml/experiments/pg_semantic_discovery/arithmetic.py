"""P67–P68. Search for repeated accounting relationships in edited Linear A lists."""
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_sign_investigation import aegean, numbers

DRAWS = 999
PANELS = {"P67": "linear-a-totals", "P68": "linear-a-balances"}


@dataclass(frozen=True)
class Entry:
    marker: int
    qualifier: tuple
    amount: Fraction
    row: int


def _entry(line, row, codes):
    words = list(line)
    if not words:
        return
    amount = Fraction()
    if re.fullmatch("[¹²³⁴⁵⁶⁷⁸⁹][⁰¹²³⁴⁵⁶⁷⁸⁹]*⁄[₁₂₃₄₅₆₇₈₉][₀₁₂₃₄₅₆₇₈₉]*", words[-1]):
        amount = Fraction(unicodedata.normalize("NFKC", words.pop()).replace("⁄", "/"))
        if amount >= 1:
            return
    if words and numbers.INTEGER.fullmatch(words[-1]):
        amount += int(words.pop())
    if not words or not amount or not all(numbers.LABEL.fullmatch(word) for word in words):
        return
    marker, *qualifier = [codes.setdefault(word, len(codes)) for word in words]
    return Entry(marker, tuple(qualifier), amount, row)


def _runs(doc, codes):
    run = []
    for row, line in enumerate(doc["lines"], 1):
        entry = _entry(line, row, codes)
        if run and (entry is None or entry.qualifier != run[-1].qualifier):
            yield run
            run = []
        if entry:
            run.append(entry)
    if run:
        yield run


def _cases(phase, parents, groups, codes):
    for parent in parents:
        for doc in groups.get(parent["group"], ()):
            for run in _runs(doc, codes):
                for end in range(3, len(run) + 1):
                    block = run[:end] if phase == "P67" else run[end-3:end]
                    amounts = [e.amount for e in block]
                    total = sum(amounts)
                    expected = total - amounts[-1] if phase == "P67" else amounts[0] - amounts[1]
                    yield dict(group=parent["group"], document=doc["id"], row=block[-1].row,
                               marker=block[-1].marker, qualifier=block[-1].qualifier,
                               numbers=list(map(str, amounts)), expected=str(expected),
                               difference=str(amounts[-1] - expected), exact=amounts[-1] == expected,
                               permuted=sum(2*x == total for x in amounts) / len(amounts),
                               constant_inputs=len(set(amounts[:-1])) == 1, last=end == len(run))


def _support(cases):
    hits = defaultdict(set)
    for case in cases:
        if case["exact"]:
            hits[case["marker"]].add(case["group"])
    return hits


def _shuffle(train, val, device):
    import torch

    slots = defaultdict(list)
    for i, case in enumerate(train):
        slots[case["last"], case["qualifier"]].append(i)
    rng = np.random.default_rng(6768)
    draws = np.tile(np.array([r["marker"] for r in train], dtype=np.int64), (DRAWS + 1, 1))
    for indices in slots.values():
        draws[1:, indices] = rng.permuted(draws[1:, indices], axis=1)
    hits = [i for i, case in enumerate(train) if case["exact"]]
    if not hits:
        return np.zeros((len(draws), len(val)), dtype=bool)
    groups = {}
    parents = torch.tensor([groups.setdefault(train[i]["group"], len(groups)) for i in hits], device=device)
    validation = torch.tensor([case["marker"] for case in val], device=device)
    matches = torch.as_tensor(draws[:, hits], device=device)[:, None, :] == validation[None, :, None]
    first = torch.where(matches, parents, len(groups)).amin(dim=-1)
    last = torch.where(matches, parents, -1).amax(dim=-1)
    return (first < last).cpu().numpy()


def _record(entry, doc, names):
    return dict(document=doc, row=entry.row, marker=names[entry.marker], amount=str(entry.amount))


def _hierarchy(parents, groups, codes, markers, names):
    subtotals, grand = [], []
    for parent in parents:
        faces = {}
        group = parent["group"]
        for doc in groups.get(group, ()):
            runs = list(_runs(doc, codes))
            for run in runs:
                start = 0
                for index, item in enumerate(run):
                    if item.marker in markers:
                        parts = run[start:index]
                        if len(parts) >= 2:
                            subtotals.append(dict(group=group, **_record(item, doc["id"], names),
                                                  numbers=[str(e.amount) for e in parts], last=index+1 == len(run),
                                                  exact=sum(e.amount for e in parts) == item.amount))
                        start = index + 1
            if runs and runs[-1][-1].row == len(doc["lines"]):
                faces[doc["id"]] = runs[-1]
        for a, left in faces.items():
            if not a.endswith("a"):
                continue
            b = a[:-1] + "b"
            right = faces.get(b, ())
            if len(right) < 2 or right[-2].marker not in markers or right[-1].marker in markers:
                continue
            repeated = [e for e in left if e.marker == right[-2].marker]
            if len(repeated) != 1 or left[0].qualifier != right[0].qualifier:
                continue
            tail = left[left.index(repeated[0]):]
            if len(tail) > 2 or any(e.marker in markers for e in tail[1:]):
                continue
            components = [_record(e, a, names) for e in tail] + [_record(right[-2], b, names)]
            combined = sum(e.amount for e in tail) + right[-2].amount
            grand.append(dict(group=group, **_record(right[-1], b, names), components=components,
                              expected=str(combined), exact=combined == right[-1].amount))
    return dict(subtotals=subtotals, grand_totals=grand)


def _decode(case, names, docs):
    doc = docs[case["document"]]
    return dict(case, marker=names[case["marker"]], qualifier=[names[x] for x in case["qualifier"]],
                scribe=doc.get("scribe") or None, site=doc.get("site") or None)


def _candidates(train, val):
    hits = _support(train)
    attributes = defaultdict(set)
    for case in train:
        for key in ("scribe", "site"):
            attributes[case["group"], key].add(case[key])
    varied = _support([case for case in train if not case["constant_inputs"]])
    for marker, parents in hits.items():
        training = [q for q in train if q["marker"] == marker]
        checks = [q for q in val if q["marker"] == marker]
        matches = [q for q in training if q["exact"]]
        confirmed = [q for q in checks if q["exact"]]
        item = dict(marker=marker, recurrent=len(parents) >= 2, training_exact_parents=sorted(parents),
                    training_n=len(training), training_exact=len(matches), varying_input_parents=len(varied[marker]),
                    validation_n=len(checks), validation_exact=len(confirmed),
                    validation_parents=len({q["group"] for q in checks}),
                    validation_exact_parents=sorted({q["group"] for q in confirmed}))
        for field in ("scribe", "site"):
            known = {q[field] for q in matches if q[field]}
            seen = {q[field] for q in train if q[field]}
            outside = [q for q in checks if q[field] and sum(
                not ({q[field], None} & attributes[g, field]) for g in parents) >= 2]
            item[field] = dict(training_hit_values=sorted(known),
                               supported_elsewhere_n=len(outside), supported_elsewhere_exact=sum(q["exact"] for q in outside),
                               validation_hits_new=sorted({q[field] for q in confirmed if q[field]} - seen),
                               validation_hits_unknown=sum(not q[field] for q in confirmed))
        yield item


def _evaluate(phase, panels, groups, device, stage):
    dataset = PANELS[phase]
    codes = {}
    train, val = [list(_cases(phase, rows, groups, codes)) for rows in panels]
    names = list(codes)
    selected = {k for k, parents in _support(train).items() if len(parents) >= 2}
    docs = {doc["id"]: doc for rows in panels for row in rows for doc in groups.get(row["group"], ())}
    training, validation = [[_decode(q, names, docs) for q in cases] for cases in (train, val)]
    audit = dict(training=training, validation=validation, candidates=list(_candidates(training, validation)),
                 recurrent_markers=[names[i] for i in sorted(selected)], interpretations_used=False,
                 scope="Exploratory arithmetic identities only. Unmarked units are unknown. Rows can overlap.")
    if phase == "P67":
        audit["hierarchy"] = _hierarchy(panels[1], groups, codes, selected, names)
    common = dict(dataset=dataset, n=len(val), train_n=len(train), eval_sha256=fingerprint([repr(q) for q in validation]))
    rows = []
    if len({q["group"] for q in val}) < 2:
        reason = "Need checks on two or more validation tablets"
        rows += [dict(common, method=method, value=None, status="BLOCKED_DATA", reason=reason, metric="exact")
                 for method in ("ordered", "permuted")]
    else:
        for method, field in (("ordered", "exact"), ("permuted", "permuted")):
            rows.append(dict(common, metric="exact", method=method, value=float(np.mean([q[field] for q in val]))))
    if len({q["group"] for q in train}) < 2 or len({q["group"] for q in val}) < 2:
        reason = "Need checks on at least two tablets per split"
        rows += [dict(common, method=method, value=None, status="BLOCKED_DATA", reason=reason, metric="verified_fraction")
                 for method in ("recurrent", "shuffled")]
    else:
        predicted = _shuffle(train, val, device)
        exact = np.array([q["exact"] for q in val])
        scores = (predicted & exact).mean(axis=1)
        audit.update(triggered=int(predicted[0].sum()), verified=int((predicted[0] & exact).sum()),
                     shuffle_verified_fraction=scores[1:].tolist())
        rows.append(dict(common, metric="verified_fraction", method="recurrent", value=float(scores[0])))
        rows.append(dict(common, metric="verified_fraction", method="shuffled", value=float(scores[1:].mean())))
    json_write(stage / f"{phase.lower()}-{dataset}.json", audit)
    return rows


def run(phase, data, arm, device, stage):
    panels = aegean.panels(data, "linear-a", arm)
    path = numbers.cached(data["cache"], numbers.FILE, True, numbers.SOURCE)
    groups = numbers._tablets(json.loads(path.read_bytes()))
    return _evaluate(phase, panels, groups, device, stage)
