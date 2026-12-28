"""P83–P84. Compare frozen parsing rules without choosing a window from the recorded total."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
import re

from ..pg_extended_research.common import json_write
from ..pg_hypothesis_research import ledger
from ..pg_semantic_discovery import arithmetic, structure
from ..pg_sign_investigation import aegean, numbers

RULES = ("strict", "divider", "wider", "uncertain")
DIVIDER = "𐄁"


def _term(line, rule):
    if not line or line[0] in (ledger.SUM, ledger.GRAND, DIVIDER) or line[-1] == DIVIDER:
        return
    words = [v for v in line if v != DIVIDER]
    if rule == "uncertain":
        words = ["UNKNOWN" if re.fullmatch(r"[A-Za-z][A-Za-z0-9₀-₉]*\+\[\?\]", v) else v for v in words]
    item = arithmetic._entry(words, 0, {})
    if item and numbers.LABEL.fullmatch(words[0]):
        return item.amount


def _window(lines, pos, rule):
    terms = []
    for line in reversed(lines[:pos]):
        term = _term(line, rule)
        if term is None:
            break
        terms.append(str(term))
    return terms[::-1] if len(terms) >= 2 else []


def _side(lines, pos, n):
    if not n or pos + 1 >= len(lines):
        return
    after = lines[pos + 1]
    entry = arithmetic._entry(after, 0, {})
    if not entry or after[0] in (ledger.SUM, ledger.GRAND):
        return
    main = arithmetic._entry(lines[pos], pos, {})
    if not main or after[1:1 + len(entry.qualifier)] != lines[pos][1:1 + len(main.qualifier)]:
        return
    marker = after[0]
    offsets = [i for i, row in enumerate(lines[pos-n:pos]) if row[0] == marker]
    if len(offsets) >= 2 and n - len(offsets) >= 2:
        return dict(marker=marker, offsets=offsets, recorded=str(entry.amount))


def _panel(rows, docs):
    original = ledger._totals(rows, docs)
    strict = {(x["document"], x["row"]): x for x in original["checks"]}
    cases = []
    for row in rows:
        for doc in docs.get(row["group"], []):
            lines = doc["lines"]
            for pos, line in enumerate(lines):
                if not line or line[0] != ledger.SUM:
                    continue
                entry = arithmetic._entry(line, pos + 1, {})
                if not entry:
                    continue
                check = strict.get((doc["id"], pos+1), {})
                terms = check.get("numbers", [])
                divider = check.get("divider_test")
                windows = dict(strict=terms, divider=[divider["extra_amount"], *terms] if divider else terms,
                               wider=_window(lines, pos, "wider"), uncertain=_window(lines, pos, "uncertain"))
                if not any(windows.values()):
                    continue
                cases.append(dict(group=row["group"], document=doc["id"], row=pos+1, observed=str(entry.amount),
                                  windows=windows, original=bool(check), side=_side(lines, pos, len(terms))))
    if sum(x["original"] for x in cases) != len(original["checks"]):
        raise ValueError("A P75 witness was lost")
    return cases, original["excluded"]


def _score(terms, target):
    if not terms:
        return dict(expected=None, gap=None, exact=False, closeness=0.)
    expected = sum(map(Fraction, terms))
    gap = Fraction(target) - expected
    return dict(expected=str(expected), gap=str(gap), exact=not gap,
                closeness=float(1 - abs(gap) / max(expected, Fraction(target))))


def _fit(train, device):
    counts = Counter(x["group"] for x in train)
    if len(counts) < 2:
        return dict(rule="strict", scores={}, fallback="Fewer than two original training objects")
    inputs = [[_score(x["windows"][r], x["observed"]) for r in RULES] for x in train]
    weights = [1 / counts[x["group"]] for x in train]
    scores = {field: ledger._mean([[r[field] for r in row] for row in inputs], weights, device)
              for field in ("exact", "closeness")}
    best = max(range(len(RULES)), key=lambda idx: (scores["exact"][idx], scores["closeness"][idx]))
    return dict(rule=RULES[best], scores={k: dict(zip(RULES, v)) for k, v in scores.items()})


def _compare(dataset, train, val, methods, focal, control, device):
    panel = [(x["group"], x["document"], x["row"], x["observed"], x["windows"]) for x in val]
    for metric in ("exact", "closeness"):
        values = [None] * len(methods)
        if val:
            values = ledger._mean([[x["scores"][k][metric] for k in methods] for x in val], [1] * len(val), device)
        yield from ledger._metrics(dataset, metric, train, panel, dict(zip(methods, values)),
                                   {focal: control}, "No eligible checks")


def _p83(parts, excluded, device, stage):
    original = [[x for x in rows if x["original"]] for rows in parts]
    fit = _fit(original[0], device)
    notes = []
    for split, rows in zip(("train", "validation"), parts):
        for x in rows:
            scores = {k: _score(terms, x["observed"]) for k, terms in x["windows"].items()}
            scores["trained"] = scores[fit["rule"]]
            x["scores"] = scores
            for rule in ("trained", "wider"):
                r = scores[rule]
                prediction = r["expected"]
                if prediction is None:
                    continue
                name = fit["rule"] if rule == "trained" else rule
                detail = (f"{'Original' if x['original'] else 'Additional'} check · {name} · "
                          f"{' + '.join(x['windows'][name])} = {prediction} · recorded {x['observed']} · gap {r['gap']}")
                claim = ("The training-selected boundary recovers the recorded total" if rule == "trained" else
                         "The wider parsing rule recovers the recorded total")
                notes.append(ledger._observation(x, split, ledger.SUM, claim, r["exact"], detail,
                                                "A heading, qualifier or divider could separate incompatible entries."))
    json_write(stage / "p83-boundaries.json", dict(fit=fit, train=parts[0], validation=parts[1],
                strict_exclusions=excluded, observations=notes))
    metrics = []
    for name, (train, val) in (("original", original), ("expanded", parts)):
        metrics.extend(_compare("linear-a-" + name, train, val, (*RULES, "trained"), "trained", "strict", device))
    return metrics


def _split(terms, offsets):
    side = [v for i, v in enumerate(terms) if i in offsets]
    main = [v for i, v in enumerate(terms) if i not in offsets]
    return main, side


def _control(terms, side):
    count = comb(len(terms), len(side["offsets"]))
    if count > 100000:
        return dict(subsets=count, exact=None, reason="More than 100,000 subsets")
    matches = sum(sum(values) == Fraction(side["recorded"])
                  for values in combinations(map(Fraction, terms), len(side["offsets"])))
    return dict(subsets=count, matches=matches, exact=matches / count)


def _p84(parts, device, stage):
    train, val = [[x for x in rows if x["original"]] for rows in parts]
    notes = []
    for split, rows in (("train", train), ("validation", val)):
        for x in rows:
            terms, side = x["windows"]["strict"], x["side"]
            main, removed = _split(terms, side["offsets"] if side else [])
            x["scores"] = dict(pooled=_score(terms, x["observed"]), separated=_score(main, x["observed"]))
            if not side:
                continue
            side.update(terms=removed, score=_score(removed, side["recorded"]), control=_control(terms, side))
            x["remaining"] = main
            for label, claim, result, total in (
                    (side["marker"], "The repeated marker has its own subtotal", side["score"], side["recorded"]),
                    (ledger.SUM, "Removing the repeated marker reconciles the main list", x["scores"]["separated"], x["observed"])):
                witness = x if label == ledger.SUM else dict(x, row=x["row"] + 1)
                notes.append(ledger._observation(witness, split, label, claim, result["exact"],
                             f"Predicted {result['expected']} · recorded {total} · gap {result['gap']}",
                             "The next row may open another account. The pattern was already noticed on HT118."))
    json_write(stage / "p84-interleaved.json", dict(train=train, validation=val, observations=notes))
    rows = list(_compare("linear-a-interleaved", train, val, ("pooled", "separated"), "separated", "pooled", device))
    support = [[x for x in entries if x["side"]] for entries in (train, val)]
    eligible = support[1]
    values = dict(repeated=None, same_size=None)
    if len({x["group"] for x in eligible}) >= 2 and all(x["side"]["control"]["exact"] is not None for x in eligible):
        scores = [[x["side"]["score"]["exact"], x["side"]["control"]["exact"]] for x in eligible]
        values.update(zip(values, ledger._mean(scores, [1]*len(eligible), device)))
    rows.extend(ledger._metrics("linear-a-secondary", "exact", *support, values, {"repeated": "same_size"},
                               "Need two validation objects with enumerable secondary totals. See descriptive cases."))
    return rows


def run(phase, data, arm, device, stage):
    docs = structure.tablets(data["cache"])
    panels = [_panel(rows, docs) for rows in aegean.panels(data, "linear-a", arm)]
    parts, excluded = zip(*panels)
    if phase == "P83":
        return _p83(parts, dict(train=excluded[0], validation=excluded[1]), device, stage)
    if phase == "P84":
        return _p84(parts, device, stage)
    raise ValueError("Unknown boundary study")
