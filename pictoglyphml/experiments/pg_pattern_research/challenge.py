"""P96. Challenge the same anonymous search on three separate development panels."""
from collections import defaultdict

import numpy as np

from ..pg_context_learning.study import ARMS, cohort
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from . import motifs
from .replication import _keys, _near

SCRIPTS = ("linear-b", "linear-a", "indus")
DRAWS, FORMULA = 99, 6


def _pieces(seq, width, step=1):
    for start in range(0, len(seq) - width + 1, step):
        part = tuple(seq[start:start+width])
        yield min(part, part[::-1])


def _families(name, rows):
    """Group aliases, shared long strings and near transcriptions before arm selection."""
    owners, links, by_length, tokens = {}, {}, defaultdict(list), {}
    for split in ("train", "validation"):
        motifs._validate([row for row in rows if row["split"] == split], split)

    def root(g):
        while g != links[g]:
            links[g] = links[links[g]]
            g = links[g]
        return g

    def add(key, group):
        earlier = owners.setdefault(key, group)
        links[root(group)] = root(earlier)

    for row in rows:
        g = row["group"]
        if (row["split"] not in ("train", "validation") or g in tokens or not g.startswith(name + ":")
                or row["tokens"] != [s for r in row["sequences"] for s in r]):
            raise ValueError("Invalid development parent, script or sequence inventory")
        tokens[g] = tuple(row["tokens"])
        links[g] = g
        by_length[len(tokens[g])].append(g)
        if name == "linear-a":
            for k in _keys(g):
                add(("id", k), g)
        for run in row["sequences"]:
            for piece in _pieces(run, FORMULA):
                add(("formula", piece), g)

    for size, groups in by_length.items():
        edits = max(int(size >= 5), size // 10)
        width = size // (edits + 1)
        index = defaultdict(set)
        for length in range(size - edits, size + 1):
            for g in by_length.get(length, ()):
                for piece in _pieces(tokens[g], width):
                    index[piece].add(g)
        for g in groups:
            candidates = set()
            for piece in _pieces(tokens[g], width, width):
                candidates.update(index[piece])
            for other in candidates:
                if root(g) == root(other):
                    continue
                a, b = tokens[g], tokens[other]
                if _near(a, b) or _near(a, b[::-1]):
                    links[root(g)] = root(other)
    members = defaultdict(list)
    for g in sorted(tokens):
        members[root(g)].append(g)
    return sorted(members.values())


def _screen(data, name, arm):
    train, held = cohort(data, name, arm)
    families = _families(name, data[name])
    validation = {r["group"] for r in held}
    keep = {min(validation.intersection(family) or family) for family in families}
    clean = [r for r in train if r["group"] in keep]
    panel = [r for r in held if r["group"] in keep]
    details = dict(raw_train=len(train), raw_validation=len(held), families=len(families),
                   retained_train=[r["group"] for r in clean], retained_validation=[r["group"] for r in panel],
                   multi_parent_families=[f for f in families if len(f) > 1])
    return clean, panel, details


def _opaque(train, held):
    code = {}

    def hide(rows):
        out = []
        for row in rows:
            runs = [[code.setdefault(t, f"s{len(code)}") for t in run] for run in row["sequences"]]
            out.append(dict(group=row["group"], split=row["split"], ordered=True, sequences=runs,
                            tokens=[s for run in runs for s in run]))
        return out

    fit = hide(train)
    catalogue = {v: k for k, v in code.items()}
    return fit, hide(held), catalogue


def _alter(rows, condition):
    if condition not in ("scrambled", "rotated"):
        raise ValueError("Unknown challenge")
    out = []
    for row in rows:
        rng = np.random.default_rng(int(fingerprint(["p96-v1", row["split"], row["group"]])[:16], 16))
        runs = [(rng.permutation(run).tolist() if condition == "scrambled" else run[1:] + run[:1])
                for run in row["sequences"]]
        out.append(dict(row, sequences=runs, tokens=[s for run in runs for s in run]))
    return out


def _challenge(train, held, arm, device, draws):
    shortlist = motifs.freeze(train, arm, draws=draws, device=device)
    panel = motifs.evaluate(held, shortlist, device, draws=draws)
    panel["nominated"] = len(shortlist["patterns"])
    panel["passes"] = sum(p["validation_p_max"] <= .05 for p in panel["patterns"])
    return panel, shortlist


def _study(data, name, arm, device, draws):
    train, held, screen = _screen(data, name, arm)
    identity = fingerprint([repr((r["group"], r["sequences"])) for r in held])
    train, held, catalogue = _opaque(train, held)
    evidence = dict(screen=screen, training_codes=catalogue, status="COMPLETE")
    if len(train) < 2 or len(held) < 2:
        evidence.update(status="BLOCKED_DATA", reason="Fewer than two families on one side after screening")
        values = {k: None for k in ("ordered", "shuffled", "rotated", "scrambled", "scrambled_expected")}
    else:
        ordered, frozen = _challenge(train, held, arm, device, draws)
        scrambled, _ = _challenge(_alter(train, "scrambled"), _alter(held, "scrambled"), arm, device, draws)
        rotated = motifs.evaluate(_alter(held, "rotated"), frozen, device, draws=draws)
        evidence.update(ordered=ordered, scrambled=scrambled, rotated=rotated)
        values = dict(ordered=ordered["hit_parents"], shuffled=ordered["expected_parents"],
                      rotated=rotated["hit_parents"], scrambled=scrambled["hit_parents"],
                      scrambled_expected=scrambled["expected_parents"])
    rows = []
    for key, hits in values.items():
        item = dict(dataset=f"{name}-challenge", metric="parent_coverage", method=key, status=evidence["status"],
                    value=hits/len(held) if hits is not None else None, n=len(held), train_n=len(train), eval_sha256=identity)
        if key == "ordered":
            item["control"] = "shuffled"
        if hits is None:
            item["reason"] = evidence["reason"]
        rows.append(item)
    return rows, evidence


def run(phase, data, arm, device, stage):
    if phase != "P96" or arm not in ARMS:
        raise ValueError("Expected a P96 challenge arm")
    rows, audits = [], {}
    for name in SCRIPTS:
        scores, audits[name] = _study(data, name, arm, device, DRAWS)
        rows.extend(scores)
    json_write(stage / "p96.json", dict(arm=arm, draws=DRAWS, formula_length=FORMULA, scripts=audits,
                                        reserved_test_evaluated=False, scope="development"))
    return rows
