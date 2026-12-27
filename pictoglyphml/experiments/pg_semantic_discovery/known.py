"""P74. Blind comparisons of different word forms with independent role references."""
import json
import re
from collections import Counter, defaultdict
from itertools import groupby
from statistics import fmean
from zipfile import ZipFile

import numpy as np

from ..pg_context_learning.study import ARMS, cohort
from ..pg_discovery_research import cuneiform as saa, order, sources
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_symbol_research.blind import _auc

DRAWS = 39
METHODS = ("context", "shuffled", "frequency")
LOGOGRAMS = {
    "VIR": "people", "MUL": "people",
    "BOS": "livestock", "OVIS": "livestock", "EQU": "livestock", "SUS": "livestock", "CAP": "livestock",
    "GRA": "grain", "HORD": "grain",
    "VIN": "liquid", "OLE": "liquid",
    "AES": "metal", "AUR": "metal",
    "LANA": "textile", "TELA": "textile",
}


def _linear(content):
    for line in (content or "").splitlines():
        run = []
        for token in line.split():
            if re.fullmatch("[1-9][0-9]*", token):
                run.append("#")
            elif re.fullmatch("[A-Za-z]+[0-9]*(?:-[A-Za-z]+[0-9]*)*", token):
                run.append(token)
            elif run:
                yield tuple(run)
                run = []
        if run:
            yield tuple(run)


def _assyria(doc, held):
    def events():
        previous = None
        for ref, nodes in groupby(saa._events(doc["cdl"]), key=lambda n: n.get("ref") if n.get("node") == "l" else None):
            if ref is None:
                previous = None
                yield None
                continue
            line, index = ref.rsplit(".", 1)
            if previous and (line, int(index)) != previous:
                yield None
            previous = (line, int(index) + 1)
            words = [n["f"] for n in nodes]
            glyphs = [saa._sign(g, ref) for g in words[0].get("gdl", [])]
            if not glyphs or not all(glyphs) or any(w.get("lang") != "akk-x-neoass" for w in words):
                yield None
                continue
            form = "".join(glyphs)
            if held is not None:
                for word in words:
                    for task, field in (("gloss", "gw"), ("pos", "pos")):
                        value = word.get(field)
                        if value and value not in ("u", "X", "?"):
                            held[task][form].add(value)
            yield form

    for okay, run in groupby(events(), key=bool):
        if okay:
            yield tuple(run)


def _load(cache, name, train, val):
    groups = {r["group"]: r for r in train + val}
    held = set(r["group"] for r in val)
    seen, runs = set(), []
    if name == "linear-b":
        labels = {"logograms": defaultdict(set)}
        for doc in json.loads(sources.cached(cache, "damos-corpus.json", True).read_bytes())["documents"]:
            key = "linear-b:" + str(doc["trismegistos"])
            if key not in groups:
                continue
            if key in seen:
                raise ValueError("Duplicate DĀMOS document")
            seen.add(key)
            stream = _linear(doc["content"])
            if key in held:
                for run in stream:
                    for token in run:
                        if token in LOGOGRAMS:
                            labels["logograms"][token].add(LOGOGRAMS[token])
            else:
                runs.extend(stream)
    else:
        labels = {task: defaultdict(set) for task in ("gloss", "pos")}
        with ZipFile(sources.cached(cache, "saao.zip", True)) as archive:
            for key, row in groups.items():
                parent = key.removeprefix("cuneiform:saao1:")
                if not re.fullmatch(r"P\d{6}", parent):
                    raise ValueError("Expected an SAAo tablet")
                doc = json.loads(archive.read(saa.PREFIX + "corpusjson/" + parent + ".json"))
                if doc["textid"] != parent or doc["project"] != saa.PROJECT or saa._sequences(doc) != row["sequences"]:
                    raise ValueError("SAAo sign stream mismatch")
                seen.add(key)
                stream = list(_assyria(doc, labels if key in held else None))
                if key not in held:
                    runs.extend(stream)
    if seen != groups.keys():
        raise ValueError("Missing development group")
    return runs, labels


def _encode(runs):
    ids = {}
    encoded = [[ids.setdefault(token, len(ids)) for token in run] for run in runs]
    return ids, np.array([x for r in encoded for x in r], dtype=int), np.repeat(np.arange(len(runs)), list(map(len, encoded)))


def _fit(tokens, groups):
    from scipy.sparse import csr_matrix

    n = int(tokens.max()) + 1
    edge = np.r_[True, groups[1:] != groups[:-1]]
    left = np.where(edge, n, np.roll(tokens, 1))
    right = np.where(np.roll(edge, -1), n, np.roll(tokens, -1))
    rows = np.tile(tokens, 2)
    columns = np.concatenate((left, right + n + 1))
    weights = .5 / np.bincount(tokens)[rows]
    return csr_matrix((weights, (rows, columns)), shape=(n, 2 * (n + 1))).sqrt()


def _similarities(profiles, targets, device):
    import torch

    vectors = torch.as_tensor(profiles[targets].toarray(), device=device)
    return (vectors @ vectors.T).cpu().numpy().round(12)


def _score(truth, supported, scores):
    """Unknowns abstain. Any comparison involving one has half credit."""
    all_pairs = int(truth.sum()) * int((~truth).sum())
    known = truth[supported]
    used = int(known.sum()) * int((~known).sum())
    return .5 + (_auc(known, scores) - .5) * used / all_pairs if used else .5


def _evaluate(dataset, runs, references, device, stage):
    ids, tokens, groups = _encode(runs)
    panel = sorted((word, next(iter(labels))) for word, labels in references.items() if len(labels) == 1)
    i, j = np.triu_indices(len(panel), 1)
    answers = np.asarray([role for _, role in panel])
    truth = answers[i] == answers[j]
    lookup = np.array([ids.get(word, -1) for word, _ in panel], dtype=int)
    supported = (lookup[i] >= 0) & (lookup[j] >= 0)
    common = dict(dataset=dataset, n=len(i), train_n=len(tokens), metric="pair_auc",
                  eval_sha256=fingerprint(map(repr, panel)))
    audit = dict(**common, forms=len(panel), training_forms=len(ids), matching_pairs=int(truth.sum()),
                 unsupported_pairs=int((~supported).sum()), ambiguous_forms=len(references) - len(panel),
                 class_counts=Counter(role for word, role in panel), held_references=panel,
                 supported_matching_pairs=int(truth[supported].sum()), training_runs=len(runs))
    path = stage / f"p74-{dataset}.json"
    if not truth[supported].any() or truth[supported].all() or not any(len(r) >= 2 for r in runs):
        reason = "Need training neighbours and supported matching and contrasting reference pairs"
        json_write(path, dict(audit, reason=reason))
        return [dict(common, method=m, status="BLOCKED_DATA", value=None, reason=reason) for m in METHODS]

    targets = lookup[lookup >= 0]
    index = np.cumsum(lookup >= 0) - 1
    a, b = index[i[supported]], index[j[supported]]
    frequencies = np.bincount(tokens)[targets]
    log_frequency = np.log(frequencies)
    frequency = np.exp(-np.abs(log_frequency[a] - log_frequency[b]))
    scores = _similarities(_fit(tokens, groups), targets, device)[a, b]
    rng = np.random.default_rng(7417)
    nulls = []
    for _ in range(DRAWS):
        shuffled = tokens[np.lexsort((rng.random(len(tokens)), groups))]
        similarity = _similarities(_fit(shuffled, groups), targets, device)[a, b]
        nulls.append(_score(truth, supported, similarity))
    values = dict(context=_score(truth, supported, scores), shuffled=fmean(nulls),
                  frequency=_score(truth, supported, frequency))
    evidence = [dict(left=panel[x][0], right=panel[y][0], similarity=float(s), same_reference=bool(v))
                for x, y, s, v in zip(i[supported], j[supported], scores, truth[supported])]
    evidence.sort(key=lambda q: -q["similarity"])
    supported_fraction = int(truth[supported].sum()) * int((~truth[supported]).sum()) / (int(truth.sum()) * int((~truth).sum()))
    audit.update(scores=values, shuffled_draws=nulls, strongest=evidence[:20], comparison_coverage=supported_fraction,
                 supported_only_auc={k: .5 + (v - .5) / supported_fraction for k, v in values.items()},
                 counterexamples=[row for row in evidence if not row["same_reference"]][:10])
    json_write(path, audit)
    return [dict(common, method=k, value=v) for k, v in values.items()]


def run(data, arm, device, stage):
    if arm not in ARMS:
        raise ValueError("Unknown P74 arm")
    rows = []
    for name in ("linear-b", "cuneiform"):
        train, held = cohort(data, name, arm)
        order._check(name, train, held)
        runs, labels = _load(data["cache"], name, train, held)
        for task, references in labels.items():
            rows.extend(_evaluate(f"{name}-{task}", runs, references, device, stage))
    return rows
