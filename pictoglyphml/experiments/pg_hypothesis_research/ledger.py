"""P75–P76. Revisit preselected Linear A markers in normalised GORILA lists."""
from collections import Counter
from fractions import Fraction

import numpy as np

from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_semantic_discovery import arithmetic, structure
from ..pg_sign_investigation import aegean

OPEN, SUM, GRAND = "KI-RO", "KU-RO", "PO-TO-KU-RO"
RULES = ("prefix", "reset", "last_pair")


def _check(inputs, amount):
    if len(inputs) < 2:
        return dict(exact=False, permuted=0., expected=None, difference=None, start=None)
    values = [x.amount for x in inputs]
    expected = sum(values)
    remaining = amount - expected
    combined = [*values, amount]
    return dict(exact=not remaining, expected=str(expected), difference=str(remaining), start=inputs[0].row,
                permuted=sum(2 * v == expected + amount for v in combined) / len(combined))


def _boundary(doc, pos, codes):
    if pos == 0:
        return "face start"
    line = doc["lines"][pos - 1]
    if arithmetic._entry(line, pos, codes):
        return "qualifier changed"
    if any(any(c in word for c in "[]?…") for word in line):
        return "uncertain notation before run"
    return "unparsed row or heading before run"


def _divider(doc, run, expected, amount, codes):
    boundary = run[0].row - 1
    if not boundary:
        return
    line = doc["lines"][boundary - 1]
    if len(line) < 3 or line[1] != "𐄁":
        return
    candidate = arithmetic._entry(line[:1] + line[2:], boundary, codes)
    if not candidate or candidate.qualifier != run[0].qualifier or candidate.qualifier:
        return
    total = Fraction(expected) + candidate.amount
    return dict(row=boundary, extra_amount=str(candidate.amount), expected=str(total), difference=str(amount - total))


def _totals(rows, docs):
    codes = {SUM: 0}
    checks, skipped = [], []
    for row in rows:
        for doc in docs.get(row["group"], []):
            counted = set()
            for run in arithmetic._runs(doc, codes):
                for i, item in enumerate(run):
                    if i < 2 or item.marker != codes[SUM]:
                        continue
                    counted.add(item.row)
                    prior = run[:i]
                    start = max((j + 1 for j, part in enumerate(prior) if part.marker == codes[SUM]), default=0)
                    subsets = (prior, prior[start:], prior[-2:])
                    rules = {rule: _check(parts, item.amount) for rule, parts in zip(RULES, subsets)}
                    checks.append(dict(group=row["group"], document=doc["id"], row=item.row,
                                       qualifier=doc["lines"][item.row - 1][1:1 + len(item.qualifier)],
                                       fractional=any(x.amount.denominator > 1 for x in run[:i + 1]),
                                       boundary=_boundary(doc, run[0].row - 1, codes),
                                       divider_test=_divider(doc, run, rules["prefix"]["expected"], item.amount, codes),
                                       numbers=[str(x.amount) for x in prior], observed=str(item.amount), rules=rules))
            for pos, line in enumerate(doc["lines"], 1):
                if SUM in line and pos not in counted:
                    reason = ("not first label" if line[0] != SUM else
                              "fewer than two compatible preceding rows" if arithmetic._entry(line, pos, codes)
                              else "no eligible amount or uncertain row")
                    skipped.append(dict(group=row["group"], document=doc["id"], row=pos, reason=reason))
    return dict(checks=checks, excluded=skipped)


def _mean(values, weights, device):
    matrix = np.asarray(values, dtype=np.float64)
    vector = np.asarray(weights, dtype=np.float64)
    if str(device).startswith("cuda"):
        import torch
        total = (torch.as_tensor(vector, device=device) @ torch.as_tensor(matrix, device=device)).cpu().numpy()
    else:
        total = vector @ matrix
    return (total / vector.sum()).round(12).tolist()


def _fit(train, device):
    counts = Counter(x["group"] for x in train)
    if len(counts) < 2:
        return dict(rule="prefix", scores={}, reason="Fewer than two training objects. Use the original rule.")
    scores = _mean([[r["exact"] - r["permuted"] for r in x["rules"].values()] for x in train],
                   [1 / counts[x["group"]] for x in train], device)
    return dict(rule=RULES[scores.index(max(scores))], scores=dict(zip(RULES, scores)))


def _observation(row, split, subject, claim, result, detail, alternative):
    relation = "inconclusive" if result is None else "supports" if result else "challenges"
    return dict(subject=subject, claim=claim, relation=relation, group=row["group"], split=split,
                detail=f"{row['document']} row {row['row']} · {detail}", alternative=alternative)


def _total_notes(audit, split):
    claim = "Reports the sum of the entire compatible prefix"
    for row in audit["checks"]:
        original = row["rules"]["prefix"]
        matched = [k for k, v in row["rules"].items() if v["start"] != original["start"] and v["exact"]]
        difference = Fraction(original["difference"])
        alternative = ("Coincidence or incomparable units" if difference == 0 else
                       "Missing input or a different unit" if difference > 0 else "Narrower scope or a different unit")
        if matched:
            alternative += ". Also fits " + ", ".join(matched)
        scope = " ".join(row["qualifier"]) or "unit unknown"
        detail = (f"{' + '.join(row['numbers'])} = {original['expected']}, recorded {row['observed']}, "
                  f"difference {difference} · {scope} · {row['boundary']}")
        if trial := row["divider_test"]:
            detail += f". Counting the preceding divided row adds {trial['extra_amount']} and leaves {trial['difference']}"
        yield _observation(row, split, SUM, claim, original["exact"], detail, alternative)
    for row in audit["excluded"]:
        yield _observation(row, split, SUM, claim, None, row["reason"], "Cannot test the arithmetic here")


def _metrics(dataset, metric, train, val, values, controls, reason=None):
    base = dict(dataset=dataset, metric=metric, train_n=len(train), n=len(val),
                eval_sha256=fingerprint([repr(x) for x in val]))
    rows = []
    for method, value in values.items():
        item = dict(base, method=method, value=value)
        if value is None:
            item.update(status="BLOCKED_DATA", reason=reason)
        if method in controls:
            item["control"] = controls[method]
        rows.append(item)
    return rows


def _p75(panels, docs, device, stage):
    train, val = [_totals(part, docs) for part in panels]
    model = _fit(train["checks"], device)
    observations = [note for split, part in (("train", train), ("validation", val)) for note in _total_notes(part, split)]
    json_write(stage / "p75-ku-ro.json", dict(training=train, validation=val, fit=model, observations=observations))
    methods = ("prefix", "permuted", "fitted", "fitted_permuted")
    checks = val["checks"]
    scores = dict.fromkeys(methods)
    if len({x["group"] for x in checks}) >= 2:
        fields = [(rule, stat) for rule in ("prefix", model["rule"]) for stat in ("exact", "permuted")]
        values = _mean([[x["rules"][r][s] for r, s in fields] for x in checks], [1] * len(checks), device)
        scores.update(zip(methods, values))
    return _metrics("linear-a-ku-ro", "exact", train["checks"], checks, scores,
                    {"prefix": "permuted", "fitted": "fitted_permuted"}, "Need two validation tablets with KU-RO sums")


def _grand(rows, docs):
    codes = {SUM: 0, GRAND: 1}
    for row in rows:
        for doc in docs.get(row["group"], ()):
            list(arithmetic._runs(doc, codes))
    report = arithmetic._hierarchy(rows, docs, codes, {0}, list(codes))
    subtotals = {(x["document"], x["row"]): x["exact"] for x in report["subtotals"]}
    for x in report["grand_totals"]:
        components = [subtotals.get((item["document"], item["row"])) for item in x["components"] if item["marker"] == SUM]
        x["component_checks"] = components
        x["joint_exact"] = False if not x["exact"] or False in components else (None if None in components else True)
    return report


def _relationships(rows, docs):
    headings = list(structure._lists(rows, docs))
    hierarchy = _grand(rows, docs)
    mentions = []
    for parent in rows:
        for doc in docs.get(parent["group"], ()):
            for pos, line in enumerate(doc["lines"], 1):
                for word in (OPEN, SUM, GRAND):
                    if word in line:
                        mentions.append(dict(group=parent["group"], document=doc["id"], row=pos, marker=word))
    return dict(headings=headings, mentions=mentions, **hierarchy)


def _relations(part, split):
    assessed = set()
    for x in part["headings"]:
        if OPEN in x["heading"]:
            assessed.add((x["document"], x["line"]))
            detail = f"Closes with {x['last']} after {len(x['amounts'])} rows including the closing row"
            yield _observation(dict(x, row=x["line"]), split, OPEN, "Heads a list ending in KU-RO", x["last"] == SUM,
                               detail, "An ordinary frequent ending could produce the same pair")
    checked = set()
    for x in part["grand_totals"]:
        if x["marker"] != GRAND:
            continue
        checked.add((x["document"], x["row"]))
        detail = f"{' + '.join(r['amount'] for r in x['components'])} = {x['expected']}, recorded {x['amount']}"
        yield _observation(x, split, GRAND, "Combines two KU-RO amounts across faces", x["exact"], detail,
                           "A cross-face match can coexist with incorrect component sums")
        tally = ", ".join({True:"matches", False:"misses", None:"uncheckable"}[s] for s in x["component_checks"])
        yield _observation(x, split, GRAND, "Both subtotals and the combined amount reconcile", x["joint_exact"],
                           f"{detail}. Component checks {tally}", "Missing entries, different units or a coincidence")
    for x in part["mentions"]:
        if x["marker"] == OPEN and (x["document"], x["row"]) not in assessed:
            yield _observation(x, split, OPEN, "Heads a list ending in KU-RO", None,
                               "Outside the heading and list criteria", "Possible different use or incomplete list")
        if x["marker"] == GRAND and (x["document"], x["row"]) not in checked:
            yield _observation(x, split, GRAND, "Combines two KU-RO amounts across faces", None,
                               "No compatible pair of intact tails", "Different structure or incomplete context")


def _predictions(train, val, device):
    priors = Counter(x["group"] for x in train)
    y = np.array([x["last"] == SUM for x in train], dtype=float)
    indicators = np.array([OPEN in x["heading"] for x in train], dtype=float)
    weights = [1 / priors[x["group"]] for x in train]
    frequency, given, coverage = _mean(np.column_stack((y, y * indicators, indicators)), weights, device)
    conditional = (given * len(priors) + 2 * frequency) / (coverage * len(priors) + 2)
    return [dict(heading=conditional if OPEN in x["heading"] else frequency, frequency=frequency) for x in val]


def _p76(panels, docs, device, stage):
    a, b = [_relationships(part, docs) for part in panels]
    observations = [note for split, part in (("train", a), ("validation", b)) for note in _relations(part, split)]
    train, val = a["headings"], b["headings"]
    scores = dict(heading=None, frequency=None)
    predictions = []
    if all(len({x["group"] for x in cases}) >= 2 for cases in (train, val)):
        predictions = _predictions(train, val, device)
        values = _mean([[1 - (p[method] - (x["last"] == SUM))**2 for method in scores]
                        for x, p in zip(val, predictions)], [1] * len(val), device)
        scores.update(zip(scores, values))
    json_write(stage / "p76-ledger.json", dict(training=a, validation=b, predictions=predictions, observations=observations))
    return _metrics("linear-a-ki-ro", "one_minus_brier", train, val, scores,
                    {"heading": "frequency"}, "Need two tablets with eligible lists per split")


def run(phase, data, arm, device, stage):
    panels = aegean.panels(data, "linear-a", arm)
    docs = structure.tablets(data["cache"])
    if phase == "P75":
        return _p75(panels, docs, device, stage)
    if phase == "P76":
        return _p76(panels, docs, device, stage)
    raise ValueError(phase)
