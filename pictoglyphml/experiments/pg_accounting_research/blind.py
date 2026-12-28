"""P87 and P90. Fixed arithmetic tests and recurrence on anonymous marker IDs."""
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_semantic_discovery import arithmetic, structure
from ..pg_sign_investigation import aegean

FAMILIES = ("strict", "broad", "repeated", "other", "hierarchy")


def _sum(parts, target):
    amounts = [x.amount for x in parts]
    expected = sum(amounts)
    difference = target.amount - expected
    pool = [*amounts, target.amount]
    total = expected + target.amount
    return dict(terms=list(map(str, amounts)), expected=str(expected), difference=str(difference),
                exact=difference == 0, permuted=sum(2 * x == total for x in pool) / len(pool))


def _case(group, doc, run, i, parts, **extra):
    item = run[i]
    return dict(group=group, document=doc, row=item.row, last=i == len(run)-1, marker=item.marker,
                qualifier=item.qualifier, observed=str(item.amount), inputs=[x.row for x in parts],
                **_sum(parts, item), **extra)


def _component(prior, item):
    return _sum(prior, item) if len(prior) >= 2 else None


def _hierarchy(group, doc, run, i, left_doc, left, j):
    x, y, z = left[j], run[i-1], run[i]
    same = left_doc == doc
    adjustment = [] if same else left[j+1:]
    first = _component(left[:j], x)
    second = _component(run[j+1:i-1] if same else run[:i-1], y)
    return _case(group, doc, run, i, [x, *adjustment, y], left_document=left_doc, same_face=same,
                 subtotal=x.marker, adjustment=[e.marker for e in adjustment], direct=_sum([x, y], z),
                 components=[first, second])


def _nested(group, docs, codes):
    faces = {d["id"]: list(arithmetic._runs(d, codes)) for d in docs}
    lengths = {d["id"]: len(d["lines"]) for d in docs}
    if len(faces) != len(docs):
        raise ValueError("Repeated face identifier")
    for doc, runs in faces.items():
        a = doc[:-1] + "a"
        left = faces[a][-1] if doc.endswith("b") and faces.get(a) else []
        for run in runs:
            for i in range(1, len(run)):
                marker = run[i-1].marker
                if marker == run[i].marker:
                    continue
                for j in range(i-1):
                    if run[j].marker == marker:
                        yield _hierarchy(group, doc, run, i, doc, run, j)
                if not left or left[-1].row != lengths[a] or left[-1].qualifier != run[i].qualifier:
                    continue
                for j in range(max(0, len(left)-2), len(left)):
                    if left[j].marker == marker:
                        yield _hierarchy(group, doc, run, i, a, left, j)


def _broad(doc, codes):
    run = []
    for row, line in enumerate(doc["lines"], 1):
        words = [t for t in line if t != "𐄁"] if line and line[0] != "𐄁" and line[-1] != "𐄁" else line
        entry = arithmetic._entry(words, row, codes)
        if entry:
            run.append(replace(entry, qualifier=()))
        elif run:
            yield run
            run = []
    if run:
        yield run


def _scan(parents, tablets, codes, blind):
    cases = {k: [] for k in FAMILIES}
    for parent in parents:
        group = parent["group"]
        docs = tablets.get(group, ())
        cases["hierarchy"].extend(_nested(group, docs, codes))
        if not blind:
            continue
        for doc in docs:
            for family, parser in (("strict", arithmetic._runs), ("broad", _broad)):
                for run in parser(doc, codes):
                    for i in range(2, len(run)):
                        prior = run[:i]
                        cases[family].append(_case(group, doc["id"], run, i, prior))
                        if family != "strict":
                            continue
                        for marker, count in Counter(e.marker for e in prior).items():
                            if count < 2 or count == i:
                                continue
                            for kind in ("repeated", "other"):
                                parts = [e for e in prior if (e.marker == marker) == (kind == "repeated")]
                                if len(parts) >= 2:
                                    cases[kind].append(_case(group, doc["id"], run, i, parts, column=marker))
    return cases


def _decode(case, names):
    row = case.copy()
    for key in ("marker", "column", "subtotal"):
        if key in row:
            row[key] = names[row[key]]
    for key in ("qualifier", "adjustment"):
        if key in row:
            row[key] = [names[k] for k in row[key]]
    return row


def _scores(checks, values, device):
    import torch

    counts = Counter(c["group"] for c in checks)
    w = torch.tensor([1 / counts[c["group"]] for c in checks], dtype=torch.float64, device=device)
    matrix = torch.tensor(values, dtype=torch.float64, device=device)
    return (matrix @ w / w.sum()).cpu().tolist()


def _metrics(dataset, train, held, metric, scores, controls, reason):
    common = dict(dataset=dataset, train_n=len(train), n=len(held), metric=metric,
                  eval_sha256=fingerprint([repr(r) for r in held]))
    for name, score in scores.items():
        row = dict(common, method=name, value=score)
        if score is None:
            row.update(status="BLOCKED_DATA", reason=reason)
        if name in controls:
            row["control"] = controls[name]
        yield row


def _note(row, split, claim, detail, result):
    return dict(group=row["group"], split=split, subject=row["marker"], claim=claim,
                detail=f"{row['document']} row {row['row']} · {detail}",
                relation="inconclusive" if result is None else "supports" if result else "challenges",
                alternative="Shared units are unconfirmed. Repeated quantities, missing rows or overlapping lists could explain the result.")


def _detail(test, row):
    return f"{' + '.join(test['terms'])} = {test['expected']}, recorded {row['observed']}, residual {test['difference']}"


def _nested_notes(row, split):
    loc = f"{row['subtotal']} on {row['left_document']} row {row['inputs'][0]} and {row['document']} row {row['inputs'][-1]}"
    direct = row["direct"]
    yield _note(row, split, "Adds two amounts with the same label", f"{loc} · {_detail(direct, row)}", direct["exact"])
    if row["adjustment"]:
        detail = f"{loc} plus {row['adjustment'][0]} on {row['left_document']} row {row['inputs'][1]} · {_detail(row, row)}"
        yield _note(row, split, "Adds both labelled amounts and the trailing A entry", detail, row["exact"])
    checks = row["components"]
    amounts = [row["terms"][0], row["terms"][-1]]
    parts = [f"{c['expected']} vs {a}" if c else f"unknown vs {a}" for c, a in zip(checks, amounts)]
    joint = row["exact"] and all(c["exact"] for c in checks if c)
    if joint and not all(checks):
        joint = None
    detail = f"{loc} · preceding sums {', '.join(parts)} · {_detail(row, row)}"
    yield _note(row, split, "Both subtotals and their combined amount reconcile", detail, joint)


def _p87(train, held, names, device, stage):
    train, held = [[_decode(x, names) for x in cases] for cases in (train, held)]
    observations = [note for split, cases in (("train", train), ("validation", held))
                    for r in cases for note in _nested_notes(r, split)]
    json_write(stage / "p87-hierarchy.json", dict(training=train, validation=held, observations=observations,
               scope="Fixed descriptive hypotheses. Previous inspection included HT 122. The two faces share one parent."))
    rows = []
    for scope, predicate in (("all", lambda r: True), ("cross", lambda r: not r["same_face"]), ("same", lambda r: r["same_face"])):
        fit, val = [[r for r in cases if predicate(r)] for cases in (train, held)]
        scores = dict.fromkeys(("including_tail", "permuted", "direct", "direct_permuted"))
        if len({r["group"] for r in val}) >= 2:
            values = [[(r["direct"] if method.startswith("direct") else r)["permuted" if method.endswith("permuted") else "exact"]
                       for r in val] for method in scores]
            scores.update(zip(scores, _scores(val, values, device)))
        rows.extend(_metrics("linear-a-hierarchy-" + scope, fit, val, "parent_exact", scores,
                             {"including_tail":"permuted", "direct":"direct_permuted"}, "Fewer than two validation objects"))
    return rows


def _fit(cases):
    support = defaultdict(set)
    for r in cases:
        if r["exact"]:
            support[r["marker"]].add(r["group"])
    return dict(support)


def _ranking(cases, support):
    counts = Counter(r["marker"] for r in cases)
    hits = {k: len(support.get(k, ())) for k in counts}
    return [dict(opaque_id=k, rank=1 + sum(n > hits[k] for n in hits.values()), training_n=counts[k],
                 exact_objects=hits[k], recurrent=hits[k] >= 2)
            for k in sorted(counts, key=lambda k: -hits[k])]


def _max_support(cases):
    """Repeat the whole candidate search within this rule under a stratified training shuffle."""
    hits = [i for i, r in enumerate(cases) if r["exact"]]
    strata = defaultdict(list)
    for i, row in enumerate(cases):
        strata[row["last"], row["qualifier"]].append(i)
    ids = np.array([r["marker"] for r in cases], dtype=np.int64)
    draws = np.tile(ids, (arithmetic.DRAWS + 1, 1))
    rng = np.random.default_rng(6768)
    for indices in strata.values():
        draws[1:, indices] = rng.permuted(draws[1:, indices], axis=1)
    maxima = []
    for draw in draws[:, hits]:
        support = Counter(label for label, _ in {(label, cases[i]["group"]) for i, label in zip(hits, draw)})
        maxima.append(max(support.values(), default=0))
    observed, null = maxima[0], maxima[1:]
    return dict(observed=observed, draws=len(null), at_least=sum(m >= observed for m in null),
                changed=int((draws[1:] != ids).any(axis=1).sum()), histogram=dict(sorted(Counter(null).items())))


def _blind_notes(family, cases, split, recurrent, singletons):
    claim = f"Marks an exact sum under the {family} rule"
    for case in cases:
        if case["marker"] in recurrent:
            result = case["exact"]
        elif split == "train" and case["marker"] in singletons:
            result = None
        else:
            continue
        detail = _detail(case, case)
        if result is None:
            detail += ". Only one training object has an exact match"
        yield _note(case, split, claim, detail, result)


def _p90(family, train, held, support, ranking, names, device, stage):
    selected = {k for k, groups in support.items() if len(groups) >= 2}
    triggered = [q["marker"] in selected for q in held]
    scores = dict.fromkeys(("recurrent", "shuffled", "permuted"))
    reason = "Need at least two objects per split"
    ready = all(len({r["group"] for r in sample}) >= 2 for sample in (train, held))
    if ready:
        shuffled = arithmetic._shuffle(train, [{"marker": r["marker"]} for r in held], device)
        if shuffled[0].tolist() != triggered:
            raise ValueError("Training recurrence and unshuffled control disagree")
        exact = [r["exact"] for r in held]
        values = [[take and hit for take, hit in zip(triggered, exact)], (shuffled[1:].mean(axis=0) * exact).tolist(),
                  [take * q["permuted"] for take, q in zip(triggered, held)]]
        scores.update(zip(scores, _scores(held, values, device)))
    training, validation = [[_decode(case, names) for case in cases] for cases in (train, held)]
    recurrent = [names[i] for i in sorted(selected)]
    singletons = [names[i] for i in sorted(support.keys() - selected)]
    notes = [note for split, cases in (("train", training), ("validation", validation))
             for note in _blind_notes(family, cases, split, recurrent, singletons)]
    candidates = []
    for candidate in ranking:
        key = candidate["opaque_id"]
        tests = [q for q in held if q["marker"] == key] if key in selected else []
        candidates.append(dict(**candidate, marker=names[key], training_exact_parents=sorted(support.get(key, ())),
                               varied_exact_parents=sorted({q["group"] for q in train if q["marker"] == key and
                                                            q["exact"] and len(set(q["terms"])) > 1}),
                               validation_n=len(tests) if key in selected else None,
                               validation_exact_parents=sorted({q["group"] for q in tests if q["exact"]}) if key in selected else None))
    audit = dict(training=training, validation=validation, candidates=candidates, recurrent=recurrent, singletons=singletons,
                 triggered=sum(triggered), verified=sum(t and q["exact"] for t, q in zip(triggered, held)),
                 observations=notes, training_shuffle_draws=arithmetic.DRAWS if ready else 0,
                 scope="Training recurrence frozen before validation. Unseen and singleton IDs abstain. Cases may overlap.")
    json_write(stage / f"p90-{family}.json", audit)
    return list(_metrics("linear-a-blind-" + family, training, validation, "parent_verified_fraction", scores,
                         {"recurrent": "shuffled"}, reason))


def run(phase, data, arm, device, stage):
    if phase not in ("P87", "P90"):
        raise ValueError("Unexpected accounting phase")
    train, held = aegean.panels(data, "linear-a", arm)
    docs = structure.tablets(data["cache"])
    codes = {}
    fit = _scan(train, docs, codes, phase == "P90")
    support = {family: _fit(cases) for family, cases in fit.items()}
    if phase == "P90":
        ranking = {k: _ranking(fit[k], support[k]) for k in FAMILIES}
        json_write(stage / "p90-blind.json", dict(ranking=ranking,
                   max_support={k: _max_support(fit[k]) for k in ("strict", "broad")},
                   scope="Training only. Equal ranks retain all ties."))
    val = _scan(held, docs, codes, phase == "P90")
    names = list(codes)
    if phase == "P87":
        return _p87(fit["hierarchy"], val["hierarchy"], names, device, stage)
    rows = []
    for key in FAMILIES:
        rows.extend(_p90(key, fit[key], val[key], support[key], ranking[key], names, device, stage))
    return rows
