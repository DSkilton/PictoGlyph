"""P85–P86. Fraction constraints and one-at-a-time masking of recorded quantities."""
import json
import unicodedata
from collections import Counter
from fractions import Fraction
from itertools import product

from ..pg_extended_research.common import json_write
from ..pg_hypothesis_research import ledger
from ..pg_semantic_discovery import structure
from ..pg_sign_investigation import aegean, numbers

SIGNS = ("A707", "A704", "A732")
DENOMINATOR = 12
GRID = tuple(product(range(1, DENOMINATOR), repeat=len(SIGNS)))
EDITION = (6, 3, 9)


def _identity(row):
    return {k: row[k] for k in ("group", "document", "row")}


def _glyphs(cache):
    records = json.loads(numbers.cached(cache, numbers.FILE, True, numbers.SOURCE).read_bytes())
    return {r["id"]: r["glyphs"].splitlines() for r in records}


def _raw(line, amount):
    whole, signs = 0, []
    for ch in line:
        name = unicodedata.name(ch, "")
        if name.startswith("AEGEAN NUMBER "):
            whole += int(unicodedata.numeric(ch))
        if name.startswith("LINEAR A SIGN A7"):
            signs.append(name.split()[3])
    if whole != int(amount) or len(signs) != int(amount.denominator > 1) or set(signs) - set(SIGNS):
        raise ValueError("Ambiguous or unmatched raw fraction line")
    return whole, signs, "\U0001076b" in line


def _equation(row, glyphs, divider):
    amounts = [*row["numbers"], row["observed"]]
    used = bool(divider and row["divider_test"])
    if used:
        amounts.insert(0, row["divider_test"]["extra_amount"])
    end = row["row"]
    face = glyphs[row["document"]]
    if not 0 < len(amounts) <= end <= len(face):
        raise ValueError("Raw and edited rows do not align")
    counts, whole, flagged, present = Counter(), 0, [], set()
    for index, value in enumerate(amounts, end - len(amounts) + 1):
        integer, signs, uncertain = _raw(face[index - 1], Fraction(value))
        weight = -1 if index == end else 1
        whole += weight * integer
        for sign in signs:
            counts[sign] += weight
            present.add(sign)
        if uncertain:
            flagged.append(index)
    return dict(**_identity(row), first_row=end - len(amounts) + 1, divider=used, flagged_rows=flagged,
                whole=whole, coefficients=[counts[s] for s in SIGNS], present=sorted(present))


def _balances(equations, mappings, device):
    import torch
    matrix = torch.tensor([x["coefficients"] for x in equations], dtype=torch.long, device=device)
    grid = torch.tensor(mappings, dtype=torch.long, device=device)
    whole = torch.tensor([x["whole"] for x in equations], dtype=torch.long, device=device)
    residual = (matrix[:, None, :] * grid[None, :, :]).sum(-1) + DENOMINATOR * whole[:, None]
    return residual.eq(0)


def _fit(equations, device):
    if not equations:
        return GRID, dict(fitted=False, reason="No training equations. Uniform grid retained.")
    counts = Counter(x["group"] for x in equations)
    matrix = _balances(equations, GRID, device)
    scores = ledger._mean(matrix.cpu().tolist(), [1 / counts[x["group"]] for x in equations], device)
    best = max(scores)
    retained = tuple(mapping for mapping, score in zip(GRID, scores) if score == best)
    return retained, dict(fitted=True, best_exact=best, training_objects=len(counts))


def _marginals(mappings):
    return {sign: sorted({m[i] for m in mappings}) for i, sign in enumerate(SIGNS)}


def _fraction_panel(train, val, glyphs, divider, device):
    training, held = [[_equation(x, glyphs, divider) for x in part if x["fractional"]] for part in (train, val)]
    retained, fit = _fit(training, device)
    fit.update(retained=len(retained), marginal_numerators=_marginals(retained))
    mask = set(retained)
    methods = ("training_or_uniform", "uniform", "edition")
    values = dict.fromkeys(methods)
    details, notes = [], []
    if held:
        hits = _balances(held, GRID, device).cpu().tolist()
        for eq, row_hits in zip(held, hits):
            compatible = [m for m, hit in zip(GRID, row_hits) if hit]
            selected = len(mask.intersection(compatible))
            edition = EDITION in compatible
            details.append(dict(**eq, compatible=len(compatible), compatible_retained=selected,
                                compatible_numerators=_marginals(compatible), edition_exact=edition,
                                fraction_retained=selected / len(retained)))
            scope = "Prefix allowing one divider" if divider else "Original prefix"
            detail = (f"{selected}/{len(retained)} retained assignments balance. "
                      f"{len(compatible)}/{len(GRID)} across the grid. Flagged rows {eq['flagged_rows']}.")
            notes.append(ledger._observation(eq, "validation", ledger.SUM, f"{scope} balances with positive twelfths",
                                             None if compatible else False, detail,
                                             "The list boundary, unit, damaged notation or fraction grid may be wrong"))
        scores = [[x["fraction_retained"], x["compatible"] / len(GRID), x["edition_exact"]] for x in details]
        values.update(zip(methods, ledger._mean(scores, [1] * len(scores), device)))
    dataset = "linear-a-fractions-" + ("divider" if divider else "prefix")
    rows = ledger._metrics(dataset, "mean_exact_share", training, held, values,
                           {"training_or_uniform": "uniform"}, "No validation equations with fractions")
    return rows, dict(fit=fit, training=training, validation=details), notes


def _p85(train, val, cache, device, stage):
    glyphs = _glyphs(cache)
    audit = dict(signs=SIGNS, denominator=DENOMINATOR, assignments=len(GRID), edition_numerators=EDITION,
                 observations=[])
    results = []
    for key, divider in (("prefix", False), ("divider", True)):
        rows, audit[key], notes = _fraction_panel(train, val, glyphs, divider, device)
        audit["observations"].extend(notes)
        results.extend(rows)
    json_write(stage / "p85-fractions.json", audit)
    return results


def _modes(values):
    counts = Counter(values)
    high = max(counts.values(), default=0)
    return sorted(v for v, n in counts.items() if n == high)


def _masks(checks, component):
    for row in checks:
        inputs = tuple(map(Fraction, row["numbers"]))
        total = Fraction(row["observed"])
        if component:
            for i, truth in enumerate(inputs):
                visible = inputs[:i] + inputs[i + 1:]
                yield dict(**_identity(row), masked_row=row["row"] - len(inputs) + i,
                           visible=visible, total=total), truth
        else:
            yield dict(**_identity(row), masked_row=row["row"], visible=inputs, total=None), total


def _predict(query, prior):
    visible, total = query["visible"], query["total"]
    amount = sum(visible) if total is None else total - sum(visible)
    return dict(arithmetic=[amount] if amount > 0 else [], visible_mode=_modes(visible), train_mode=prior)


def _credit(predictions, truth):
    return 1 / len(predictions) if truth in predictions else 0.


def _masked_panel(train, val, component, device):
    training = list(_masks(train, component))
    prior = _modes(truth for _, truth in training)
    held = list(_masks(val, component))
    details, notes = [], []
    for query, truth in held:
        guesses = _predict(query, prior)
        credits = {k: _credit(v, truth) for k, v in guesses.items()}
        balanced = sum(query["visible"]) + truth == query["total"] if component else sum(query["visible"]) == truth
        details.append(dict(**_identity(query), masked_row=query["masked_row"], observed=str(truth),
                            balanced=balanced, visible=list(map(str, query["visible"])),
                            visible_total=str(query["total"]) if component else None,
                            guesses={k: list(map(str, v)) for k, v in guesses.items()}, credit=credits))
        if not component:
            notes.append(ledger._observation(query, "validation", ledger.SUM, "Visible entries recover the hidden total",
                                             bool(credits["arithmetic"]),
                                             f"Sum {guesses['arithmetic'][0]}, written amount {truth}",
                                             "A partial list can miss entries. A matching sum is also the P75 check."))
    methods = ("arithmetic", "visible_mode", "train_mode")
    values = dict.fromkeys(methods)
    diagnostics = {}
    if held:
        counts = Counter(x["group"] for x in details)
        scores = [[r["credit"][m] for m in methods] for r in details]
        weights = [1 / counts[x["group"]] for x in details]
        values.update(zip(methods, ledger._mean(scores, weights, device)))
        if not prior:
            values["train_mode"] = None
        diagnostics["objects"] = len(counts)
        diagnostics["covered"] = sum(bool(x["guesses"]["arithmetic"]) for x in details)
        diagnostics["omitting_object"] = {}
        if len(counts) > 1:
            for group in sorted(counts):
                kept = [w if x["group"] != group else 0 for x, w in zip(details, weights)]
                diagnostics["omitting_object"][group] = ledger._mean(scores, kept, device)[0]
        for name, exact in (("balanced", True), ("unbalanced", False)):
            subset = [r for r in details if r["balanced"] == exact]
            hits = {m: sum(r["credit"][m] for r in subset) for m in methods if values[m] is not None}
            diagnostics[name] = dict(n=len(subset), objects=len({r["group"] for r in subset}), hits=hits,
                                     abstentions=sum(not r["guesses"]["arithmetic"] for r in subset))
    dataset = "linear-a-mask-" + ("component" if component else "total")
    control = "visible_mode" if component else "train_mode"
    rows = ledger._metrics(dataset, "equal_parent_exact", training, held, values, {"arithmetic": control},
                           "No validation masks" if not held else "No training amounts")
    return rows, dict(training_modes=list(map(str, prior)), validation=details, diagnostics=diagnostics), notes


def _p86(train, val, device, stage):
    audit, results = dict(observations=[]), []
    for key, component in (("component", True), ("total", False)):
        rows, audit[key], notes = _masked_panel(train, val, component, device)
        audit["observations"].extend(notes)
        results.extend(rows)
    json_write(stage / "p86-masked.json", audit)
    return results


def run(phase, data, arm, device, stage):
    if phase not in ("P85", "P86"):
        raise ValueError("Unknown quantity phase")
    train, val = aegean.panels(data, "linear-a", arm)
    docs = structure.tablets(data["cache"])
    checks = [ledger._totals(rows, docs)["checks"] for rows in (train, val)]
    if phase == "P85":
        return _p85(*checks, data["cache"], device, stage)
    return _p86(*checks, device, stage)
