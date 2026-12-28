"""Parent-level discovery, geographical and period contrasts, and challenges."""
from collections import Counter, defaultdict
from itertools import combinations, product
import re

import numpy as np
import torch

from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from .panels import split

SCRIPTS = ("linear-a", "linear-b")
DRAWS, LIMIT, MIN_CELL = 499, 8, 5
DISTANCES = (1, 2)
SEEDS = dict(pair=1071, ordered=1072, site=1091, period=1101)
FAMILIES = ("pair", "ordered")


def _names(rows):
    return [row["group"] for row in rows]


def _alphabet(rows):
    totals = Counter(token for row in rows for token in set(row["tokens"]))
    return sorted(token for token, n in totals.items() if n >= 2)


def _incidence(rows, alphabet):
    lookup = {token: i for i, token in enumerate(alphabet)}
    flags = np.zeros((len(rows), len(alphabet)), dtype=bool)
    for i, row in enumerate(rows):
        flags[i, [lookup[t] for t in row["tokens"] if t in lookup]] = True
    return flags


def _trades(rows, alphabet, draws, rng):
    """Conditional exchanges between fixed same-context partners preserve both binary margins."""
    flags = _incidence(rows, alphabet)
    samples = np.tile(flags, (draws + 1, 1, 1))
    blocks = defaultdict(list)
    for i, row in enumerate(rows):
        blocks[tuple(row.get(k) for k in ("site", "period", "object_type"))].append(i)
    trials = np.arange(1, draws + 1)[:, None]
    for ids in blocks.values():
        ids.sort(key=lambda i: fingerprint(["partners-v1", rows[i]["group"]]))
        for a, b in zip(ids[::2], ids[1::2]):
            pool, = np.nonzero(flags[a] ^ flags[b])
            cut = int(flags[a, pool].sum())
            if 0 < cut < len(pool):
                shuffled = rng.permuted(np.tile(pool, (draws, 1)), axis=1)
                samples[trials, a, shuffled] = np.arange(len(pool)) < cut
                samples[trials, b, shuffled] = np.arange(len(pool)) >= cut
    return samples


def _pairs(rows, frozen, draws, rng, device):
    alphabet = sorted({s for r in rows for s in r["tokens"]} | {s for p in frozen or [] for s in p["signs"]})
    x = torch.as_tensor(_trades(rows, alphabet, draws, rng), device=device)
    index = {s: i for i, s in enumerate(alphabet)}
    if frozen is None:
        eligible = _alphabet(rows)
        keys = list(combinations(eligible, 2))
        x = x[:, :, [index[s] for s in eligible]].float()
        ix, iy = torch.triu_indices(x.shape[2], x.shape[2], 1, device=device)
        counts = torch.bmm(x.transpose(1, 2), x)[:, ix, iy].int()
        return [dict(kind="pair", signs=list(k)) for k in keys], counts, None
    a, b = ([index[p["signs"][k]] for p in frozen] for k in (0, 1))
    votes = x[:, :, a] & x[:, :, b]
    return frozen, votes.sum(1, dtype=torch.int32), votes.any(2).cpu().numpy()


def _ordered(rows, frozen, draws, rng, device):
    alphabet = _alphabet(rows) if frozen is None else sorted({s for p in frozen for s in p["signs"]})
    index = {s: i for i, s in enumerate(alphabet)}
    if frozen is None:
        frozen_keys = [dict(kind="ordered", signs=[a, b], distance=d) for d, a, b in product(DISTANCES, alphabet, alphabet)]
    else:
        frozen_keys = frozen
    size = len(index)+1
    codes = np.zeros((max(DISTANCES)+1, size, size), dtype=np.int64)
    for i, item in enumerate(frozen_keys, 1):
        a, b = item["signs"]
        codes[item["distance"], index[a], index[b]] = i
    runs = defaultdict(list)
    for parent, row in enumerate(rows):
        for run in row["sequences"]:
            if len(run) > 1:
                runs[len(run)].append((parent, [index.get(t, -1) for t in run]))
    parts = []
    trials = draws + 1
    for width, blocks in sorted(runs.items()):
        parent, signs = zip(*blocks)
        x = np.tile(np.asarray(signs, dtype=np.int32), (trials, 1, 1))
        x[1:] = rng.permuted(x[1:], axis=2)
        for d in DISTANCES:
            if d < width:
                key = codes[d, x[:, :, :-d], x[:, :, d:]]
                key = key * len(rows) + np.asarray(parent)[None, :, None]
                parts.append(key.reshape(trials, -1))
    keys = np.concatenate(parts, axis=1) if parts else np.empty((trials, 0), dtype=np.int64)
    keys.sort(axis=1)
    keys[:, 1:][keys[:, 1:] == keys[:, :-1]] = 0
    out = torch.zeros((trials, len(frozen_keys)+1), dtype=torch.int32, device=device)
    labels = torch.as_tensor(keys // len(rows), device=device)
    out.scatter_add_(1, labels, torch.ones_like(labels, dtype=torch.int32))
    union = None
    if frozen is not None:
        union = np.zeros((trials, len(rows)), dtype=bool)
        trial, pos = np.nonzero(keys >= len(rows))
        union[trial, keys[trial, pos] % len(rows)] = True
    return frozen_keys, out[:, 1:], union


def _matches(row, p):
    if p["kind"] == "pair":
        return all(s in row["tokens"] for s in p["signs"])
    if p["kind"] == "ordered":
        a, b = p["signs"]
        d = p["distance"]
        return any((a, b) in zip(run, run[d:]) for run in row["sequences"])
    return row.get(p["kind"]) == p[p["kind"]] and p["signs"][0] in row["tokens"]


def _score(rows, keys, counts, training, families):
    """Center symmetrically and compare each observation to the maximum over every searched column."""
    if not keys:
        return []
    trials = len(counts)
    hits = counts[0]
    sums = counts.sum(0, dtype=torch.int32)
    excess = counts * trials - sums
    maxima = excess[1:].amax(1)
    if training:
        eligible = torch.nonzero((hits >= 2) & (excess[0] > 0)).flatten()
        if len(eligible) > LIMIT:
            cutoff = torch.topk(excess[0, eligible], LIMIT).values[-1]
            eligible = eligible[excess[0, eligible] >= cutoff]
    else:
        eligible = torch.arange(len(keys), device=counts.device)
    gaps = excess[0, eligible]
    exceed = (maxima[:, None] >= gaps).sum(0)
    stats = torch.stack((eligible, hits[eligible], sums[eligible]-hits[eligible], gaps, exceed), dim=1).cpu().tolist()
    if training:
        stats.sort(key=lambda v: (-v[3], v[0]))
    result = []
    for i, (pos, found, total, gap, above) in enumerate(stats):
        parents = [r["group"] for r in rows if _matches(r, keys[pos])]
        if len(parents) != found:
            raise ValueError("Object witnesses disagree with permutation scoring")
        p_max = min(1., families * (above + 1) / trials)
        if training:
            if not i or stats[i-1][3] != gap:
                rank = i+1
            item = dict(keys[pos], train=found, expected=total/(trials-1), p_max=p_max, rank=rank, training_parents=parents)
        else:
            item = dict(keys[pos], validation=found, validation_expected=total/(trials-1),
                        validation_p_max=p_max, validation_parents=parents)
        result.append(item)
    return result


def _scan(rows, kind, device, draws, frozen=None):
    rng = np.random.default_rng(SEEDS[kind] + (10000 if frozen is not None else 0))
    if kind in FAMILIES:
        method = _pairs if kind == "pair" else _ordered
        keys, counts, union = method(rows, frozen, draws, rng, device)
    else:
        keys, counts, union = _context(rows, kind, frozen, draws, rng, device)
    scores = _score(rows, keys, counts, frozen is None, 2 if kind in FAMILIES else 1)
    return scores, len(keys), union


def freeze(train, device="cpu", draws=DRAWS, kinds=FAMILIES):
    if draws < 1 or any(r["split"] != "train" for r in train) or len(set(_names(train))) != len(train):
        raise ValueError("Need distinct training parents and positive draws")
    patterns, counts = [], {}
    for kind in kinds:
        items, counts[kind], _ = _scan(train, kind, device, draws)
        patterns.extend(items)
    return dict(searched=sum(counts.values()), counts=counts, patterns=patterns, train_n=len(train),
                training=fingerprint(_names(train)))


def evaluate(held, frozen, device="cpu", draws=DRAWS):
    if any(r["split"] != "validation" for r in held) or len(set(_names(held))) != len(held):
        raise ValueError("Expected distinct validation parents")
    panels, patterns = {}, []
    for kind in frozen["counts"]:
        keys = [p for p in frozen["patterns"] if p["kind"] == kind]
        if not keys:
            continue
        items, _, union = _scan(held, kind, device, draws, keys)
        patterns.extend(items)
        hits = union.sum(axis=1)
        panels[kind] = dict(hit_parents=int(hits[0]), expected_parents=float(hits[1:].mean()))
    return dict(frozen, patterns=patterns, coverage=panels, n=len(held), status="COMPLETE")


def _period_key(row):
    match = re.fullmatch(r"(lh|mm|lm) (i{1,3})([ab]?)([12]?)", row.get("period") or "")
    if not match or not row.get("site") or not row.get("object_type"):
        return None
    return row["site"], row["object_type"], match[1], bool(match[3]), bool(match[4])


def _period_cells(rows):
    cells = defaultdict(Counter)
    for r in rows:
        key = _period_key(r)
        if key:
            cells[key][r["period"]] += 1
    return {key: {period for period, n in counts.items() if n >= MIN_CELL} for key, counts in cells.items()}


def _period_panel(rows, allowed):
    return [r for r in rows if r.get("period") in allowed.get(_period_key(r), ())]


def _context(rows, kind, frozen, draws, rng, device):
    labels = [row[kind] for row in rows]
    names = sorted(set(labels) | {p[kind] for p in frozen or []})
    index = {s: i for i, s in enumerate(names)}
    alphabet = _alphabet(rows) if frozen is None else sorted({p["signs"][0] for p in frozen})
    if frozen is None:
        eligible = sorted(k for k, n in Counter(labels).items() if n >= MIN_CELL)
        keys = [dict(kind=kind, signs=[s], **{kind: k}) for k, s in product(eligible, alphabet)]
    else:
        keys = frozen
    flags = torch.as_tensor(_incidence(rows, alphabet), device=device)
    signs = {s: i for i, s in enumerate(alphabet)}
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        group = (r.get("period"), r.get("object_type")) if kind == "site" else _period_key(r)
        groups[group, len(set(r["tokens"])).bit_length()].append(i)
    shuffled = np.tile([index[k] for k in labels], (draws+1, 1))
    for ids in groups.values():
        shuffled[1:, ids] = rng.permuted(shuffled[1:, ids], axis=1)
    target = torch.as_tensor(shuffled, device=device)
    site = [index[p[kind]] for p in keys]
    token = [signs[p["signs"][0]] for p in keys]
    if frozen is None:
        x = torch.zeros((draws+1, len(names), len(rows)), device=device)
        x.scatter_(1, target[:, None, :], 1.)
        return keys, (x @ flags.float())[:, site, token].int(), None
    votes = (target[:, :, None] == torch.tensor(site, device=device)) & flags[:, token]
    return keys, votes.sum(1, dtype=torch.int32), votes.any(2).cpu().numpy()


def _distribution(train, held, field):
    a, b = (Counter(r.get(field) or "(missing)" for r in rows) for rows in (train, held))
    return {key: dict(train=a[key], validation=b[key]) for key in sorted(a.keys() | b.keys())}


def _sites(pattern, train, held):
    sign = pattern["signs"][0]
    counts = _distribution(train, held, "site")
    by_site = _distribution(*([r for r in rows if sign in r["tokens"]] for rows in (train, held)), "site")
    pattern["sites"] = {s: dict(train_n=totals["train"], n=totals["validation"],
                               **by_site.get(s, dict(train=0, validation=0))) for s, totals in counts.items()}
    pattern["recurring_sites"] = [s for s, info in pattern["sites"].items() if info["train"] and info["validation"]]


def _formulas(row):
    for run in row["sequences"]:
        width = min(4, len(run))
        if width >= 3:
            for i in range(len(run)-width+1):
                seq = tuple(run[i:i+width])
                yield min(seq, seq[::-1])


def opportunities(rows, pattern):
    required = Counter(pattern["signs"])
    if pattern["kind"] == "pair":
        return sum(required <= Counter(r["tokens"]) for r in rows)
    return sum(any(len(run) > pattern["distance"] and required <= Counter(run)
                   for run in r["sequences"]) for r in rows)


def _challenge(train, held, result, frozen, device, draws):
    sites = Counter(r["site"] for r in train if r.get("site"))
    dominant = min(sites, key=lambda s: (-sites[s], s)) if sites else None
    rest = [r for r in held if r.get("site") and r["site"] != dominant]
    outside = evaluate(rest, frozen, device, draws) if dominant and len(rest) >= MIN_CELL else None
    seen = {formula for r in train for formula in _formulas(r)}
    clean = set()
    for r in held:
        formulas = set(_formulas(r))
        if seen.isdisjoint(formulas):
            clean.add(r["group"])
        seen.update(formulas)
    result.update(dominant_site=dominant, formula_screen_n=len(clean), outside_n=len(rest),
                  outside_coverage=outside["coverage"] if outside else {})
    for i, p in enumerate(result["patterns"]):
        external = outside["patterns"][i] if outside else None
        hits = set(p["validation_parents"])
        by_site = Counter(r["site"] for r in held if r["group"] in hits and r.get("site"))
        reduced = sorted(hits & clean)
        challenge = dict(no_formula=len(reduced), no_formula_parents=reduced, by_site=dict(by_site),
                         weakest_leave_site_out=sum(by_site.values()) - max(by_site.values(), default=0),
                         outside=external["validation"] if external else None,
                         outside_expected=external["validation_expected"] if external else None,
                         outside_p_max=external["validation_p_max"] if external else None)
        if p["kind"] == "ordered":
            challenge.update(outside_opportunities=opportunities(rest, p), outside_n=len(rest))
        support, against = [], []
        if p["p_max"] <= .05:
            support.append("Training excess cleared the full search correction.")
        else:
            against.append("Training excess did not clear the full search correction.")
        if p["validation_p_max"] <= .05:
            support.append("Validation excess cleared the frozen family correction.")
        else:
            against.append("Frequency and shuffled placement remain plausible on validation.")
        if len(reduced) >= 2:
            support.append(f"{len(reduced)} witnesses survive the formula screen.")
        else:
            against.append("Fewer than two witnesses survive the formula screen.")
        if challenge["weakest_leave_site_out"] >= 2:
            support.append("At least two witnesses remain after dropping any one recorded site.")
        else:
            against.append("One site can account for all but at most one witness with a known site.")
        if challenge.get("outside_opportunities") == 0:
            against.append(f"No intact run outside {dominant} in validation could contain this order. Transfer is untested.")
        elif external and external["validation_p_max"] <= .05:
            support.append(f"Validation excess persists outside {dominant}.")
        else:
            against.append(f"No corrected evidence outside {dominant}." if external else "Too few other-site objects.")
        p.update(challenge=challenge, for_evidence=support, against_evidence=against, survives=not against)


def _study(phase, train, held, device, draws):
    if set(_names(train)) & set(_names(held)):
        raise ValueError("Training and validation share an object")
    kinds = {"P109": ("site",), "P110": ("period",)}.get(phase, FAMILIES)
    meta = {}
    reason = None
    if phase == "P110":
        meta["periods"] = _distribution(train, held, "period")
        cells = {k: v for k, v in _period_cells(train).items() if len(v) >= 2}
        meta["training_cells"] = []
        for key, labels in sorted(cells.items()):
            counts = _distribution(_period_panel(train, {key: labels}), _period_panel(held, {key: labels}), "period")
            meta["training_cells"].append(dict(site=key[0], object_type=key[1], periods=sorted(labels), counts=counts))
        train = _period_panel(train, cells)
        held = _period_panel(held, cells)
        if not train:
            reason = "No two comparable period labels have five training objects each at the same site and on the same support."
    if phase == "P109":
        train, held = ([r for r in rows if r.get("site")] for rows in (train, held))
        meta["sites"] = _distribution(train, held, "site")
        if len({r["site"] for r in train}) < 2 or len({r["site"] for r in held}) < 2:
            reason = "Need more than one recorded site on each side."
    frozen = freeze(train, device, draws, kinds) if train else dict(train_n=0, counts={}, searched=0, patterns=[])
    if phase == "P110" and not reason:
        valid = _period_cells(held)
        if any(not labels <= valid.get(k, set()) for k, labels in cells.items()):
            reason = "At least one frozen period cell has fewer than five validation objects."
    if reason or not held or not frozen["patterns"]:
        return dict(frozen, **meta, n=len(held), status="BLOCKED_DATA", coverage={},
                    reason=reason or "No eligible repeated excess or no validation objects."), held
    result = evaluate(held, frozen, device, draws)
    result.update(meta)
    if phase == "P109":
        for pattern in result["patterns"]:
            _sites(pattern, train, held)
    if phase == "P113":
        _challenge(train, held, result, frozen, device, draws)
    return result, held


def run(phase, data, arm, device, stage):
    if phase not in ("P107", "P109", "P110", "P113"):
        raise ValueError("Unknown discovery phase")
    scripts, rows = {}, []
    for name in SCRIPTS:
        train, held = split(data, name, arm)
        result, panel = _study(phase, train, held, device, DRAWS)
        scripts[name] = result
        outside = phase == "P113"
        groups = result.get("outside_coverage", {}) if outside else result["coverage"]
        if outside:
            panel = [r for r in panel if r.get("site") and r["site"] != result.get("dominant_site")]
        for kind in {"P109": ("site",), "P110": ("period",)}.get(phase, FAMILIES):
            group = groups.get(kind)
            for method, key in (("observed", "hit_parents"), ("shuffled", "expected_parents")):
                item = dict(dataset=f"{name}-{kind}" + ("-outside" if outside else ""), method=method,
                            metric="parent_coverage", n=len(panel), train_n=result["train_n"],
                            status="COMPLETE" if group else "BLOCKED_DATA",
                            eval_sha256=fingerprint(_names(panel)), value=group[key]/len(panel) if group else None)
                if not group:
                    item["reason"] = result.get("reason", "No nominations or too few objects for the challenge.")
                if method == "observed":
                    item["control"] = "shuffled"
                rows.append(item)
    json_write(stage / (phase.lower()+".json"), dict(arm=arm, draws=DRAWS, scripts=scripts,
               reserved_test_evaluated=False, scope="development"))
    return rows
