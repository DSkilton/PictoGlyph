"""Rank anonymous ordered pairs by recurrence across SigLA parents, then open validation."""
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

from ..pg_contextual_research.comparisons import split
from ..pg_integrated_research.design import fingerprint

DRAWS = 999
SEED = 9101
LIMIT = 8


def _encode(rows, codes, fit):
    result = []
    for row in rows:
        if row.get("ordered") is not True or not row["sequences"]:
            raise ValueError("Expected ordered, nonempty SigLA sequences")
        runs = []
        for sequence in row["sequences"]:
            if not isinstance(sequence, list) or not sequence or any(not isinstance(t, str) or not t for t in sequence):
                raise ValueError("Expected nonempty runs of sign identifiers")
            if fit:
                runs.append([codes.setdefault(t, len(codes)) for t in sequence])
            else:
                runs.append([codes.get(t, -1) for t in sequence])
        result.append((row["group"], runs))
    return result


def _scores(parents, width, draws, seed, frozen=None):
    """One vote per parent, pair and draw. Missing pairs have zero support."""
    rng = np.random.default_rng(seed)
    space = width * width
    offset = space * np.arange(draws + 1, dtype=np.int64)[:, None]
    records = []
    for _, runs in parents:
        blocks = []
        for run in runs:
            if len(run) < 2:
                continue
            matrix = np.tile(np.asarray(run, dtype=np.int64), (draws + 1, 1))
            matrix[1:] = rng.permuted(matrix[1:], axis=1)
            left, right = matrix[:, :-1], matrix[:, 1:]
            ids = left * width + right
            valid = (left >= 0) & (right >= 0)
            if frozen is not None:
                valid &= np.isin(ids, frozen)
            blocks.append((offset + ids)[valid])
        if blocks:
            records.append(np.unique(np.concatenate(blocks)))
    if frozen is not None and (not records or not len(frozen)):
        return {k: dict(hits=0, expected=0., score=0, max_exceedances=draws) for k in frozen}
    if not records:
        return {}
    keys, support = np.unique(np.concatenate(records), return_counts=True)
    trial, pair = np.divmod(keys, space)
    totals = np.bincount(pair, weights=support, minlength=space).astype(np.int64)
    excess = support * (draws + 1) - totals[pair]
    min_total = np.min(totals if frozen is None else totals[frozen])
    maxima = np.full(draws + 1, -min_total, dtype=np.int64)
    np.maximum.at(maxima, trial, excess)
    result = {}
    observed = dict(zip(pair[trial == 0].tolist(), support[trial == 0].tolist()))
    for key in observed if frozen is None else frozen:
        hits = observed.get(key, 0)
        gap = int(hits * (draws + 1) - totals[key])
        result[key] = dict(hits=hits, expected=(int(totals[key]) - hits) / draws, score=gap,
                           max_exceedances=int(np.count_nonzero(maxima[1:] >= gap)))
    return result


def _select(scores, limit):
    ordered = sorted((k for k in scores if scores[k]["score"] > 0), key=lambda k: (-scores[k]["score"], k))
    shortlist = {}
    for i, key in enumerate(ordered):
        if not i or scores[key]["score"] != scores[ordered[i-1]]["score"]:
            rank = i + 1
        if rank > limit:
            break
        shortlist[key] = dict(scores[key], rank=rank)
    return shortlist


def _graph(rows, draws=DRAWS, seed=SEED, limit=LIMIT):
    if any(not isinstance(row.get("group"), str) or not row["group"].strip() for row in rows):
        raise ValueError("Missing SigLA parent identifier")
    train, held = split(rows)
    if len(train) < 2 or not held or draws < 1 or limit < 1:
        raise ValueError("Need training and validation groups, positive draws and a shortlist")
    codes = {}
    training = _encode(sorted(train, key=lambda x: x["group"]), codes, True)
    width = len(codes)
    scores = _scores(training, width, draws, seed)
    selected = _select(scores, limit)
    signature = fingerprint([str((k, r["rank"], r["score"])) for k, r in selected.items()])
    validation = _encode(sorted(held, key=lambda x: x["group"]), codes, False)
    replay = _scores(validation, width, draws, seed + 1, list(selected))
    names = list(codes)
    nodes, edges = {}, []
    witnesses = defaultdict(list)
    for part, objects in (("train", training), ("validation", validation)):
        for group, runs in objects:
            present = {a * width + b for run in runs for a, b in pairwise(run) if min(a, b) >= 0}
            for key in selected.keys() & present:
                witnesses[key].append((part, group))
    for key, fit in selected.items():
        a, b = divmod(key, width)
        x, y = names[a], names[b]
        pid = f"pair:linear-a:{x}:{y}"
        held_stats = replay[key]
        nodes[pid] = dict(id=pid, type="pattern", label=f"{x} → {y}", rank=fit["rank"],
                          train=fit["hits"], validation=held_stats["hits"],
                          controls=f"Shuffled training mean {fit['expected']:.2f}, validation mean {held_stats['expected']:.2f}",
                          training_max=f"{fit['max_exceedances']}/{draws} shuffled searches reached this excess",
                          validation_max=f"{held_stats['max_exceedances']}/{draws} shuffled shortlists reached this excess")
        for sign, role in ((x, "first_sign"), (y, "second_sign")):
            sid = f"sign:linear-a:{sign}"
            nodes[sid] = dict(id=sid, type="sign", label=sign, corpus="linear-a")
            edges.append(dict(source=pid, target=sid, relation=role))
        if len(witnesses[key]) != fit["hits"] + held_stats["hits"]:
            raise ValueError("Pair support and graph witnesses disagree")
        for part, group in witnesses[key]:
            oid = "object-" + fingerprint([group])[:24]
            nodes[oid] = dict(id=oid, label=group, type="object", split=part, corpus="linear-a")
            edges.append(dict(source=pid, target=oid, relation="observed_in" if part == "train" else "recurred_in"))
    return dict(title="Linear A · Blind pair search",
                note=f"{len(scores):,} observed pairs from {len(train)} training objects. The top {limit} positive excesses "
                     f"and ties were frozen before checking {len(held)} validation objects. Each object votes once per pair. "
                     f"{draws} shuffles preserve each sign run. Catalogue adjacency can cross words and carries no translation.",
                nodes=list(nodes.values()), edges=edges, directed=True, scope="exploratory development",
                training_approved=False, reserved_test_evaluated=False, seed=seed, draws=draws, shortlist_sha256=signature,
                train_objects=len(train), validation_objects=len(held), signs=width, observed_pairs=len(scores))


def _annotate(graph, docs):
    """Only after selection and replay, reveal catalogue labels and editorial word boundaries."""
    nodes = {n["id"]: n for n in graph["nodes"]}
    names, kinds = defaultdict(set), defaultdict(set)
    pairs = {node["id"]: node for node in graph["nodes"] if node["type"] == "pattern"}
    contexts = defaultdict(set)
    for parent, faces in docs.items():
        for face in faces:
            signs = face["attestations"]
            ids = [a["series"] + str(a["number"]) if a["kind"] != "blank" else "" for a in signs]
            for code, a in zip(ids, signs):
                if a["sign"]:
                    names[code].add(a["sign"])
                kinds[code].add(a["kind"])
            for i, (a, b) in enumerate(pairwise(ids)):
                pid = f"pair:linear-a:{a}:{b}"
                if pid not in pairs:
                    continue
                left, right = signs[i]["word"], signs[i + 1]["word"]
                if left is None or right is None:
                    state = "unmarked"
                elif left != right:
                    state = "across words"
                else:
                    extends = ((i > 0 and signs[i-1]["word"] == left) or
                               (i+2 < len(signs) and signs[i+2]["word"] == right))
                    state = "within longer word" if extends else "whole word"
                contexts[pid, parent].add(state)
    for n in graph["nodes"]:
        if n["type"] == "sign":
            n["catalogue"] = ", ".join(sorted(names[n["label"]] or kinds[n["label"]]))
    complete = defaultdict(int)
    for edge in graph["edges"]:
        node = nodes[edge["target"]]
        if node["type"] != "object":
            continue
        pid = edge["source"]
        states = contexts[pid, node["label"]]
        if not states:
            raise ValueError("Catalogue witness absent from the source")
        edge["evidence"] = ", ".join(sorted(states))
        complete[pid] += int("whole word" in states)
    for pid, node in pairs.items():
        a, b = node["label"].split(" → ")
        node["catalogue"] = " → ".join(nodes["sign:linear-a:" + k]["catalogue"] for k in (a, b))
        node["word_spans"] = f'{complete[pid]} of {node["train"] + node["validation"]} objects have a complete indexed two-sign word'


def _context(graph, docs, rows):
    """Audit recurrence and opportunities by recorded site after the blind search has finished."""
    sites = {}
    for group in {r["group"] for r in rows}:
        labels = {str(f.get("site") or "").strip().casefold() for f in docs[group]}
        sites[group] = next(iter(labels)).title() if len(labels) == 1 and "" not in labels else None
    by_id = {n["id"]: n for n in graph["nodes"]}
    witnesses = defaultdict(set)
    for e in graph["edges"]:
        if e["relation"] in ("observed_in", "recurred_in"):
            witnesses[e["source"]].add(by_id[e["target"]]["label"])
    site_nodes = {}
    for node in by_id.values():
        if node["type"] == "object":
            parent = node["label"]
            for key in ("period", "typology"):
                node[key] = sorted({face[key] for face in docs[parent] if face.get(key)})
            if site := sites[parent]:
                sid = "sigla:site:" + site.casefold()
                site_nodes[sid] = dict(id=sid, label=site, type="site", corpus="linear-a")
                graph["edges"].append(dict(source=node["id"], target=sid, relation="catalogued_site"))
        if node["type"] != "pattern":
            continue
        a, b = node["label"].split(" → ")
        seen = witnesses[node["id"]]
        counts = defaultdict(lambda: [0, 0])
        for r in rows:
            if not any(a in run and b in run and (a != b or run.count(a) > 1) for run in r["sequences"]):
                continue
            group = r["group"]
            tally = counts[sites[group] or "Unknown"]
            tally[0] += int(group in seen)
            tally[1] += 1
        if sum(hits for hits, _ in counts.values()) != len(seen):
            raise ValueError("A pair has no opportunity on its recorded parent")
        node["sites"] = {s: f"{k} of {n}" for s, (k, n) in sorted(counts.items(), key=lambda x: (-x[1][0], x[0]))}
    graph["nodes"].extend(site_nodes.values())
    graph["site_check"] = ("Descriptive only. Counts pool training and validation after ranking. Each denominator "
                           "counts objects containing both signs in one continuous run, in any order. "
                           "The site links show only objects supporting a shortlisted pair.")


def discover(cache: Path) -> dict:
    from ..pg_discovery_research import sources
    from ..pg_sign_investigation.aegean import sigla_docs

    keys, credit = sources.PANELS["P58"]["linear-a"]
    path = sources.cached(cache, keys[0], True)
    rows, _ = sources.rows_for("linear-a", sources.catalogues.linear_a(path))
    graph = _graph(rows)
    docs = sigla_docs(cache)
    _annotate(graph, docs)
    _context(graph, docs, rows)
    return dict(graph, credit=credit, input_sha256=sources.FILES[keys[0]][2])
