"""P63. Locate edition-coded quantity slots, then test exact arithmetic separately."""
import json
import re
from collections import defaultdict
from itertools import groupby

import numpy as np

from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from .aegean import panels, sigla_docs, sign
from .assets import cached

FILE = "gorila-inscriptions.json"
SOURCE = ("https://raw.githubusercontent.com/ryanpavlicek/pyaegean/33fea0fb41c470193a1209e0d20a322f2fb1a0d7/"
          "src/aegean/data/bundled/lineara/inscriptions.json", 720651,
          "1b063579d67b5a15fa879c9084a093c8701a23ea17d59f4d7c06a8fdf1a4f714")
CREDIT = ("George Douros via lineara.xyz and R. Pavlicek, pyaegean v0.85.3 · normalized Linear A tablet entries "
          "after GORILA (Godart & Olivier) · bundled JSON marked Apache-2.0 by pyaegean")
INTEGER = re.compile(r"[1-9][0-9]*")
LABEL = re.compile(r"(?:[A-Za-z][A-Za-z0-9₀-₉]*|\*[0-9]+[a-zA-Z]*)(?:[-+](?:[A-Za-z][A-Za-z0-9₀-₉]*|\*[0-9]+[a-zA-Z]*))*")


def prepare(cache, offline):
    cached(cache, FILE, offline, SOURCE)
    url, size, digest = SOURCE
    return {"linear-a-quantities": dict(credit=CREDIT, files={FILE: dict(url=url, bytes=size, sha256=digest)})}


def _tablets(documents):
    groups = defaultdict(list)
    for doc in documents:
        shelf = re.fullmatch(r"([A-Z]+)([0-9]+)[ab]?", doc["id"])
        if shelf and doc["support"] == "Tablet":
            groups[f"linear-a:{shelf[1]} {shelf[2]}"].append(doc)
    return groups


def _items(line):
    for token in line:
        if INTEGER.fullmatch(token):
            yield token, True
        elif LABEL.fullmatch(token):
            yield token, False
        else:
            yield None, False


def _runs(dataset, doc):
    if dataset == "linear-a-fractions":
        yield [(sign(item), item["kind"] == "fraction") for item in doc["attestations"]]
    elif dataset == "linear-b-quantities":
        for line in (doc["content"] or "").splitlines():
            yield list(_items(line.split()))
    else:
        for line in doc["lines"]:
            yield list(_items(line))


def _cases(dataset, rows, groups):
    for row in rows:
        for doc in groups.get(row["group"], ()):
            for line, run in enumerate(_runs(dataset, doc), 1):
                for index, ((previous, _), (token, label)) in enumerate(zip(run, run[1:]), 1):
                    if previous and token:
                        yield row["group"], doc["id"], line, index, previous, int(label)


def _ap(labels, scores):
    order = np.argsort(-scores)
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    tp = np.cumsum(labels[order])[ends]
    return float(np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / tp[-1])


def _predict(train, val, device):
    index = {}
    columns = np.array([index.setdefault(x[-2], len(index)) for x in train])
    queries = [index.get(x[-2], len(index)) for x in val]
    labels = np.array([x[-1] for x in train], dtype=float)
    counts = np.bincount(columns, minlength=len(index) + 1)
    rng = np.random.default_rng(6317)
    draws = np.tile(labels, (20, 1))
    start = 0
    for _, samples in groupby(train, key=lambda x: x[0]):
        end = start + sum(1 for _ in samples)
        draws[1:, start:end] = rng.permuted(draws[1:, start:end], axis=1)
        start = end
    if str(device).startswith("cuda"):
        import torch
        votes = torch.as_tensor(draws, device=device)
        ids = torch.as_tensor(columns, device=device)
        hits = votes.new_zeros((len(draws), len(counts))).index_add_(1, ids, votes).cpu().numpy()
    else:
        hits = np.array([np.bincount(columns, weights=y, minlength=len(counts)) for y in draws])
    rates = (hits + 2 * labels.mean()) / (counts + 2)
    leaders = [dict(previous=t, n=int(counts[i]), positive=int(hits[0, i]), rate=float(rates[0, i]))
               for t, i in index.items() if counts[i] >= 3]
    return rates[:, queries], sorted(leaders, key=lambda item: -item["rate"])


def _positions(dataset, panels, groups, device, stage):
    train, val = (list(_cases(dataset, rows, groups)) for rows in panels)
    common = dict(dataset=dataset, n=len(val), train_n=len(train), metric="average_precision",
                  eval_sha256=fingerprint([repr(q) for q in val]))
    audit = dict(train_positive=sum(x[-1] for x in train), validation_positive=sum(x[-1] for x in val),
                 train_groups=len({x[0] for x in train}), validation_groups=len({x[0] for x in val}))
    path = stage / f"p63-{dataset}.json"
    if any(min(len({x[0] for x in cases if x[-1] == y}) for y in (0, 1)) < 2 for cases in (train, val)):
        json_write(path, audit)
        return [dict(common, method=m, value=None, status="BLOCKED_DATA", reason="Need two parents per class on each side")
                for m in ("context", "frequency", "shuffled")]
    rates, leaders = _predict(train, val, device)
    labels = np.array([q[-1] for q in val])
    scores = [_ap(labels, r) for r in rates]
    cases = [dict(group=group, document=doc, row=line, offset=i, previous=t, positive=y, score=float(score))
             for (group, doc, line, i, t, y), score in zip(val, rates[0])]
    audit.update(training_contexts=leaders, validation=cases, shuffle_ap=scores[1:])
    json_write(path, audit)
    uniform = np.full(len(labels), audit["train_positive"] / len(train))
    values = dict(context=scores[0], frequency=_ap(labels, uniform), shuffled=float(np.mean(scores[1:])))
    return [dict(common, method=method, value=value) for method, value in values.items()]


def _prefixes(rows, groups):
    for row in rows:
        for doc in groups.get(row["group"], ()):
            values = []
            for line_no, line in enumerate(doc["lines"], 1):
                if len(line) < 2 or not INTEGER.fullmatch(line[-1]) or not all(LABEL.fullmatch(t) for t in line[:-1]):
                    values = []
                    continue
                values.append(int(line[-1]))
                if len(values) >= 3:
                    total = sum(values)
                    yield dict(group=row["group"], document=doc["id"], row=line_no, marker=line[0], numbers=values.copy(),
                               exact=2 * values[-1] == total, permuted=sum(2 * x == total for x in values) / len(values))


def _arithmetic(panels, groups, stage):
    train, val = (list(_prefixes(rows, groups)) for rows in panels)
    candidates = defaultdict(set)
    for case in train:
        if case["exact"]:
            candidates[case["marker"]].add(case["group"])
    markers = sorted(m for m, parents in candidates.items() if len(parents) >= 2)
    digest = fingerprint([repr(q) for q in val])
    audit = dict(training_exact_parents={k: sorted(v) for k, v in candidates.items()}, recurrent_markers=markers,
                 training=train, validation=val, marker_checks=[])
    for marker in markers:
        checks = [q for q in val if q["marker"] == marker]
        audit["marker_checks"].append(dict(marker=marker, eligible=len(checks), exact=sum(q["exact"] for q in checks),
                                           parents=len({q["group"] for q in checks})))
    if not markers:
        audit["marker_status"] = "No recurring training marker with exact matches on two or more tablets"
    dataset = "linear-a-arithmetic"
    json_write(stage / f"p63-{dataset}.json", audit)
    common = dict(dataset=dataset, n=len(val), train_n=len(train), metric="exact", eval_sha256=digest)
    if len({q["group"] for q in val}) < 2:
        return [dict(common, method=m, value=None, status="BLOCKED_DATA", reason="Need two validation tablets with eligible sums")
                for m in ("prefix_sum", "permuted")]
    return [dict(common, method=m, value=float(np.mean([q[k] for q in val]))) for m, k in (("prefix_sum", "exact"), ("permuted", "permuted"))]


def run(data, arm, device, stage):
    cache = data["cache"]
    a, b = (panels(data, name, arm) for name in ("linear-a", "linear-b"))
    tablets = _tablets(json.loads(cached(cache, FILE, True, SOURCE).read_bytes()))
    damos = {"linear-b:" + str(doc["trismegistos"]): [doc] for doc in json.loads((cache / "damos-corpus.json").read_bytes())["documents"]}
    rows = _positions("linear-a-quantities", a, tablets, device, stage)
    rows += _positions("linear-a-fractions", a, sigla_docs(cache), device, stage)
    rows += _positions("linear-b-quantities", b, damos, device, stage)
    return rows + _arithmetic(a, tablets, stage)
