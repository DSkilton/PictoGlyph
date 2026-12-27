"""P69–P70. Rank anonymous labels from records of quantities on other objects."""
import json
import re
import unicodedata
from collections import defaultdict
from typing import NamedTuple

import numpy as np

from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_sign_investigation import aegean, numbers

FRACTION = re.compile(r"([1-9][0-9]*)⁄([1-9][0-9]*)")
METHODS = ("profile", "shuffled", "frequency", "popularity")
DRAWS = 99


class Case(NamedTuple):
    group: str
    document: str
    row: int
    offset: int
    marker: str
    positive: bool
    amount: str = ""
    preceding_pair: tuple = ()


def _entry(items):
    if len(items) < 2:
        return None
    if numbers.INTEGER.fullmatch(items[-1]):
        label_end, fractional = len(items) - 1, False
    else:
        ratio = FRACTION.fullmatch(unicodedata.normalize("NFKC", items[-1]))
        if not ratio or int(ratio[1]) >= int(ratio[2]):
            return None
        label_end, fractional = len(items) - 1 - bool(numbers.INTEGER.fullmatch(items[-2])), True
    if label_end and all(numbers.LABEL.fullmatch(x) for x in items[:label_end]):
        return label_end - 1, fractional


def _amounts(rows, tablets):
    for row in rows:
        for doc in tablets.get(row["group"], ()):
            for line_no, line in enumerate(doc["lines"], 1):
                match = _entry(line)
                if match is not None:
                    index, fractional = match
                    yield Case(row["group"], doc["id"], line_no, index + 1, line[index], fractional,
                               " ".join(line[index+1:]))


def _components(rows, docs):
    for row in rows:
        doc = docs[row["group"]]
        for line_no, line in enumerate((doc["content"] or "").splitlines(), 1):
            tokens = line.split()
            for i, label in enumerate(tokens[:-1]):
                if numbers.LABEL.fullmatch(label) and numbers.INTEGER.fullmatch(tokens[i+1]):
                    linked = i >= 2 and bool(numbers.LABEL.fullmatch(tokens[i-2]) and numbers.INTEGER.fullmatch(tokens[i-1]))
                    yield Case(row["group"], doc["id"], line_no, i + 1, label, linked, tokens[i+1],
                               tuple(tokens[i-2:i]) if linked else ())


def _signs(rows, docs, training):
    for row in rows:
        for doc in docs[row["group"]]:
            if doc["typology"] != "Tablet":
                continue
            items = doc["attestations"]
            for i, item in enumerate(items):
                marker = aegean.sign(item)
                if marker is None or item["kind"] not in ("syllable", "logogram"):
                    continue
                if training:
                    positive = i + 1 < len(items) and items[i+1]["kind"] == "fraction"
                else:
                    positive = item["kind"] == "logogram"
                yield Case(row["group"], doc["id"], 1, i + 1, marker, positive)


def _profiles(train, device):
    import torch

    labels, pairs = {}, {}
    groups = defaultdict(list)
    for index, case in enumerate(train):
        labels.setdefault(case.marker, len(labels))
        pairs.setdefault((case.group, case.marker), len(pairs))
        groups[case.group].append(index)
    rnd = np.random.default_rng(6970)
    samples = np.tile(np.array([r.positive for r in train], dtype=float), (DRAWS + 1, 1))
    for indices in groups.values():
        samples[1:, indices] = rnd.permuted(samples[1:, indices], axis=1)
    ids = torch.tensor([pairs[(r.group, r.marker)] for r in train], device=device)
    cols = torch.tensor([labels[m] for _, m in pairs], device=device)
    votes = torch.as_tensor(samples, device=device)
    hits = votes.new_zeros((len(votes), len(pairs))).index_add_(1, ids, votes)
    per_object = hits / torch.bincount(ids, minlength=len(pairs))
    totals = votes.new_zeros((len(votes), len(labels))).index_add_(1, cols, per_object)
    counts = torch.bincount(cols, minlength=len(labels))
    prior = samples[0].mean()
    rates = torch.where(counts >= 2, (totals + 2 * prior) / (counts + 2), prior)
    predictions = np.full((len(votes), len(labels) + 1), prior)
    predictions[:, :-1] = rates.cpu().numpy()
    return labels, predictions.round(12), np.r_[counts.cpu().numpy(), 0]


def _parents(cases):
    return [len({r.group for r in cases if r.positive == flag}) for flag in (False, True)]


def _candidates(train, labels, scores):
    examples = defaultdict(list)
    for case in train:
        examples[case.marker].append(case)
    results = []
    for marker, cases in examples.items():
        negative, positive = _parents(cases)
        if positive >= 2:
            results.append(dict(marker=marker, score=float(scores[labels[marker]]), positive_parents=positive,
                                negative_parents=negative, n=len(cases), positives=sum(r.positive for r in cases)))
    return sorted(results, key=lambda r: -r["score"])


def _checks(candidates, val):
    by_label = defaultdict(list)
    for case in val:
        by_label[case.marker].append(case)
    for candidate in candidates:
        cases = by_label[candidate["marker"]]
        negative, positive = _parents(cases)
        yield dict(marker=candidate["marker"], n=len(cases), positives=sum(r.positive for r in cases),
                   positive_parents=positive, negative_parents=negative)


def _evaluate(phase, name, train, val, device, stage, note):
    if {r.group for r in train} & {r.group for r in val}:
        raise ValueError("Repeated parent across partitions")
    path = stage / f"{phase.lower()}-{name}.json"
    common = dict(dataset=name, metric="average_precision", n=len(val), train_n=len(train),
                  eval_sha256=fingerprint([repr(case) for case in val]))
    counts = [_parents(panel) for panel in (train, val)]
    audit = dict(scope=note, training_parents_by_class=counts[0], validation_parents_by_class=counts[1],
                 training=[r._asdict() for r in train], validation=[r._asdict() for r in val], candidates=[])
    if min(*counts[0], *counts[1]) < 2:
        reason = "Each class needs at least two distinct training and two validation objects"
        json_write(path, dict(audit, reason=reason))
        return [dict(common, method=m, status="BLOCKED_DATA", value=None, reason=reason) for m in METHODS]
    labels, scores, counts = _profiles(train, device)
    ids = np.array([labels.get(r.marker, len(labels)) for r in val])
    truth = np.array([r.positive for r in val], dtype=float)
    ranked = scores[:, ids]
    ap = [float(numbers._ap(truth, row)) for row in ranked]
    audit["candidates"] = _candidates(train, labels, scores[0])
    audit["candidate_checks"] = list(_checks(audit["candidates"], val))
    audit["shuffled_average_precision"] = ap[1:]
    for entry, score, count in zip(audit["validation"], ranked[0], counts[ids]):
        entry.update(score=float(score), training_parents=int(count))
    json_write(path, audit)
    values = dict(profile=ap[0], shuffled=float(np.mean(ap[1:])), frequency=float(truth.mean()),
                  popularity=float(numbers._ap(truth, counts[ids])))
    return [dict(common, method=method, value=value) for method, value in values.items()]


def run(phase, data, arm, device, stage):
    cache = data["cache"]
    train, val = aegean.panels(data, "linear-a", arm)
    if phase == "P70":
        docs = aegean.sigla_docs(cache)
        return _evaluate(phase, "linear-a-logograms", list(_signs(train, docs, True)), list(_signs(val, docs, False)),
                         device, stage, "Training positives precede a fraction. Validation positives are editorial logograms, a broad proxy for item labels. No commodity identity is established.")
    if phase != "P69":
        raise ValueError(phase)
    b = aegean.panels(data, "linear-b", arm)
    raw = numbers.cached(cache, numbers.FILE, True, numbers.SOURCE)
    tablets = numbers._tablets(json.loads(raw.read_bytes()))
    documents = json.loads((cache / "damos-corpus.json").read_bytes())["documents"]
    damos = {"linear-b:" + str(doc["trismegistos"]): doc for doc in documents}
    if len(damos) != len(documents):
        raise ValueError("Repeated DĀMOS identifier")
    result = _evaluate(phase, "linear-a-fractional", list(_amounts(train, tablets)), list(_amounts(val, tablets)),
                       device, stage, "Positive amounts have a recorded exact fractional component, including mixed numbers. No physical unit is assigned.")
    left, right = (list(_components(panel, damos)) for panel in b)
    return result + _evaluate(phase, "linear-b-component", left, right, device, stage,
                              "A label and integer immediately follow a label and integer on the same line. These may be separate items or smaller units.")
