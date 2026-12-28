"""P95. Blind marker and exact quantity rule search with joint within-list randomisation."""
from collections import defaultdict
from fractions import Fraction
import json
from math import lcm

import numpy as np

from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_semantic_discovery import arithmetic
from ..pg_sign_investigation import aegean, numbers

DRAWS = 999
RULES = ("repeat", "double", "difference", "subtotal")
MIN_PARENTS = 2


def _amounts(run, rng, draws):
    scale = lcm(*(entry.amount.denominator for entry in run))
    units = [int(entry.amount * scale) for entry in run]
    dtype = np.int64 if 2 * sum(units) <= np.iinfo(np.int64).max else object
    samples = np.tile(np.array(units, dtype=dtype), (draws + 1, 1))
    samples[1:] = rng.permuted(samples[1:], axis=1)
    return scale, samples


def _cases(parents, tablets, codes, seed, draws):
    rng = np.random.default_rng(seed)
    seen = set()
    for group in sorted(row["group"] for row in parents):
        for doc in tablets.get(group, ()):
            if doc["id"] in seen:
                raise ValueError("Repeated account face")
            seen.add(doc["id"])
            for run in arithmetic._runs(doc, codes):
                if len(run) < 2:
                    continue
                scale, amounts = _amounts(run, rng, draws)
                for i, entry in enumerate(run[1:], 1):
                    previous = amounts[:, i-1]
                    guesses = dict(repeat=previous, double=2 * previous)
                    if i >= 2:
                        guesses.update(difference=abs(previous - amounts[:, i-2]), subtotal=amounts[:, :i].sum(axis=1))
                    row = dict(group=group, document=doc["id"], row=entry.row, marker=entry.marker,
                               qualifier=entry.qualifier, position=i+1, length=len(run), observed=str(entry.amount),
                               inputs=[str(r.amount) for r in run[:i]], predictions={})
                    for rule, values in guesses.items():
                        expected = Fraction(int(values[0]), scale)
                        row["predictions"][rule] = dict(expected=str(expected), difference=str(entry.amount-expected),
                                                        exact=entry.amount == expected)
                    yield row, {rule: values == amounts[:, i] for rule, values in guesses.items()}


def _keys(row):
    return row["marker"], (row["position"], row["length"])


def _search(cases, device, draws, frozen=None):
    """One support vote per physical parent, even across multiple runs or faces."""
    import torch

    support = defaultdict(dict)
    if frozen is not None:
        for key, rule in frozen.items():
            support[key, rule] = {}
    for row, outcomes in cases:
        for key in _keys(row):
            for rule, hits in outcomes.items():
                if frozen is not None and frozen.get(key) != rule:
                    continue
                parents = support[key, rule]
                parents[row["group"]] = parents.get(row["group"], False) | hits
    if not support:
        return {}
    trials = draws + 1
    counts = np.zeros((len(support), trials), dtype=np.int64)
    for i, parents in enumerate(support.values()):
        for hits in parents.values():
            counts[i] += hits
    matrix = torch.as_tensor(counts, device=device)
    excess = matrix * trials - matrix.sum(dim=1, keepdim=True)
    maxima = excess[:, 1:].amax(dim=0)
    p_max = ((maxima[None, :] >= excess[:, :1]).sum(dim=1) + 1).cpu().tolist()
    result = {}
    for i, ((key, rule), parents) in enumerate(support.items()):
        observed = int(counts[i, 0])
        null_total = int(counts[i, 1:].sum())
        result[key, rule] = dict(rule=rule, opportunities=len(parents), hits=observed, expected=null_total/draws,
                                 excess_numerator=observed * draws - null_total, p_max=p_max[i]/trials,
                                 hit_parents=sorted(g for g, p in parents.items() if p[0]))
    return result


def _nominate(search):
    by_key = defaultdict(list)
    for (key, rule), result in search.items():
        if result["hits"] >= MIN_PARENTS and result["excess_numerator"] > 0:
            by_key[key].append((result["excess_numerator"], rule))
    frozen = {}
    for key, options in by_key.items():
        best = max(value for value, _ in options)
        winners = [rule for value, rule in options if value == best]
        if len(winners) == 1:
            frozen[key] = winners[0]
    return frozen


def _reveal(search, names, frozen):
    records = []
    for (key, rule), result in search.items():
        info = dict(marker=names[key], marker_id=key) if isinstance(key, int) else dict(position=key[0], length=key[1])
        records.append(dict(**info, **result, nominated=frozen.get(key) == rule))
    return records


def _details(cases, names, frozen, validation):
    for row, _ in cases:
        marker, position = _keys(row)
        checks = row["predictions"]
        if validation:
            checks = {k: v for k, v in checks.items() if k in (frozen.get(marker), frozen.get(position))}
        yield dict(row, marker_id=marker, marker=names[marker], qualifier=[names[i] for i in row["qualifier"]],
                   nominated=frozen.get(marker), position_only=frozen.get(position), predictions=checks)


def _score(cases, frozen, draws, key_index):
    groups = sorted({row["group"] for row, _ in cases})
    index = {g: i for i, g in enumerate(groups)}
    covered = set()
    successes = np.zeros((len(groups), draws + 1), dtype=bool)
    for row, hits in cases:
        rule = frozen.get(_keys(row)[key_index])
        if rule in hits:
            covered.add(row["group"])
            successes[index[row["group"]]] |= hits[rule]
    observed = successes[:, 0].astype(float)
    scores = successes.sum(axis=0)
    gain = observed - successes[:, 1:].mean(axis=1)
    interval = None
    if len(groups) >= 2 and covered:
        rng = np.random.default_rng(95003)
        changes = rng.choice(gain, (1000, len(gain))).mean(axis=1)
        interval = np.quantile(changes, [.025, .975]).tolist()
    return dict(parents=len(groups), covered=len(covered), verified=int(scores[0]),
                shuffled_verified=float(scores[1:].mean()), hit_parents=[g for g in groups if observed[index[g]]],
                p=(1 + int((scores[1:] >= scores[0]).sum()))/(draws + 1) if covered else None,
                gain_parent_bootstrap_95=interval)


def _evaluate(panels, tablets, arm, device, stage, draws=DRAWS):
    if draws < 1:
        raise ValueError("Need at least one shuffle")
    train, held = panels
    codes = {}
    fit = list(_cases(train, tablets, codes, 95001, draws))
    search = _search(fit, device, draws)
    frozen = _nominate(search)
    train_codes = list(codes)
    checks = list(_cases(held, tablets, codes, 95002, draws))
    validation = _search(checks, device, draws, frozen)
    names = list(codes)
    scores = _score(checks, frozen, draws, 0)
    position = _score(checks, frozen, draws, 1)
    train_n = len({row["group"] for row, _ in fit})
    n = scores["parents"]
    audit = dict(arm=arm, rules=RULES, draws=draws, minimum_training_parents=MIN_PARENTS,
                 training_names_sha256=fingerprint(train_codes), training_parents=train_n,
                 training_search=_reveal(search, names, frozen), validation_search=_reveal(validation, names, frozen),
                 training=list(_details(fit, names, frozen, False)), validation=list(_details(checks, names, frozen, True)),
                 nominated=scores, position_only=position, reserved_test_evaluated=False,
                 note="Exact marker associations only. Unmarked units remain unknown. Each parent counts at most once.")
    json_write(stage / "p95.json", audit)
    digest = fingerprint([repr((r["group"], r["document"], r["row"], r["position"], r["length"])) for r, _ in checks])
    shared = dict(dataset="linear-a-quantities", metric="parent_verified_fraction", n=n,
                  train_n=train_n, eval_sha256=digest)
    results = []
    for method, count in (("nominated", scores["verified"]), ("shuffled", scores["shuffled_verified"]),
                          ("position_only", position["verified"])):
        row = dict(shared, method=method)
        if method == "nominated":
            row["control"] = "shuffled"
        if min(n, train_n) < MIN_PARENTS:
            row.update(value=None, status="BLOCKED_DATA", reason="Need two eligible parents in both partitions")
        else:
            row.update(value=count/n)
        results.append(row)
    return results


def run(phase, data, arm, device, stage):
    if phase != "P95":
        raise ValueError("Expected P95")
    panels = aegean.panels(data, "linear-a", arm)
    path = numbers.cached(data["cache"], numbers.FILE, True, numbers.SOURCE)
    tablets = numbers._tablets(json.loads(path.read_bytes()))
    return _evaluate(panels, tablets, arm, device, stage)
