"""Evaluate fixed questions and keep the decision gate independent of development answers."""
from pathlib import Path

import numpy as np
import torch

from ..pg_image_library import sequence as old
from ..pg_unified import features, ranking
from . import evidence, panels, training

FORMAT = "pg-missing-147-v1"
EXPERTS = ("counts", "graph", "metadata", *training.ROUTED, "specialist")
ROUTES = ("equal", "static", "soft", "hard", "top2")


def summary(panel, scores, method, phase, baseline):
    target = panel["validation"][1].numpy()
    one = ranking.credit(scores, target)
    three = ranking.credit(scores, target, 3)
    groups, ids = np.unique(panel["parents"], return_inverse=True)
    counts = np.bincount(ids)
    sums = np.bincount(ids, weights=one)
    change = one - baseline
    return dict(phase=phase, method=method, n=len(one), parents=len(groups), unseen=int((target < 0).sum()),
                top1=float(one.mean()), top3=float(three.mean()), equal_parent_top1=float((sums / counts).mean()),
                gain_pp=float(change.mean() * 100), improved=int((change > 0).sum()), declined=int((change < 0).sum()),
                credit_by_parent=sums.tolist())


def _statistical(panel):
    return evidence.statistical(panel["reference"], panel["validation"][0], panel["attrs"])


def compare(data, cache, seed, epochs, device, calibrating):
    references, rows, forecasts, fits = {}, {}, {}, {}
    methods = training.matrix()
    for key, panel in data.items():
        candidates = _statistical(panel)
        forecasts[key] = {m: candidates[m] for m in EXPERTS[:3]}
        if not calibrating:
            y = panel["validation"][1].numpy()
            baseline = ranking.credit(candidates["counts"], y)
            references[key] = baseline
            rows[key] = [summary(panel, p, name, "P140" if name in ("frequency", "counts") else "P146", baseline)
                         for name, p in candidates.items()]
    for name in training.ROUTED if calibrating else methods:
        model, fits[name] = training.acquire(cache, name, data, seed, epochs, device)
        for key, panel in data.items():
            probs = training.probabilities(model, key, panel["validation"][0], device)
            if name in training.ROUTED:
                forecasts[key][name] = probs
            if not calibrating:
                rows[key].append(summary(panel, probs, name, methods[name][0], references[key]))
        del model
    for key, panel in data.items():
        model, fits["specialist-" + key] = training.acquire(cache, training.BASE, {key: panel}, seed, epochs, device)
        probs = training.probabilities(model, key, panel["validation"][0], device)
        forecasts[key]["specialist"] = probs
        if not calibrating:
            rows[key].append(summary(panel, probs, "specialist", "P145", references[key]))
    return forecasts, fits, rows


def run(records, arm, seed, epochs, device, cache, stage):
    inner, final = panels.split(records, arm)
    calibration = panels.prepare(inner)
    inputs, small, _ = compare(calibration, cache, seed, epochs, device, True)
    gate = evidence.fit_gate([(inputs[key], p["validation"][1].numpy()) for key, p in calibration.items()])
    controls = evidence.fit_gate([({name: inputs[key][name] for name in EXPERTS[:3]}, p["validation"][1].numpy())
                                  for key, p in calibration.items()])
    if tuple(gate["experts"]) != EXPERTS:
        raise ValueError("Missing or reordered experts")
    del inputs, calibration
    data = panels.prepare(final)
    scores, main, rows = compare(data, cache, seed, epochs, device, False)
    usage, cohorts = {}, {}
    for key, panel in data.items():
        y = panel["validation"][1].numpy()
        baseline = ranking.credit(scores[key]["counts"], y)
        groups, counts = np.unique(panel["parents"], return_counts=True)
        cohorts[key] = dict(train_parents=panel["groups"], train_gaps=len(panel["train"][1]),
                            fit_parents=len(inner[key]["train"]), calibration_parents=len(inner[key]["validation"]),
                            vocabulary=len(panel["tokens"]), questions=panels.fingerprint(final[key]["validation"]),
                            parent_counts=counts.tolist(), parent_hash=panels.fingerprint(groups.tolist()))
        usage[key] = {}
        comparison = {name: scores[key][name] for name in EXPERTS[:3]}
        for mode, (probs, weights) in evidence.route(controls, comparison).items():
            method = "stat-" + mode
            rows[key].append(summary(panel, probs, method, "P146", baseline))
            usage[key][method] = dict(zip(EXPERTS[:3], weights.mean(axis=0).tolist(), strict=True))
        for mode, (probs, weights) in evidence.route(gate, scores.pop(key)).items():
            rows[key].append(summary(panel, probs, mode, "P146", baseline))
            usage[key][mode] = dict(zip(EXPERTS, weights.mean(axis=0).tolist(), strict=True))
    reader = dict(format=FORMAT, gate=gate, controls=controls, references={k: p["reference"] for k, p in data.items()})
    torch.save(reader, stage / "reader.pt")
    return dict(arm=arm, seed=seed, gate=gate, controls=controls, usage=usage, calibration=small, final=main, cohorts=cohorts,
                rows=rows, reserved_test_evaluated=False)


def _inputs(ref, left, right, metadata):
    if (not all(isinstance(side, (tuple, list)) and 1 <= len(side) <= old.WIDTH for side in (left, right))
            or any(not isinstance(t, str) or not t.strip() for t in [*left, *right])
            or set(metadata) - set(features.FIELDS)):
        raise ValueError("Supply 1–4 intact tokens per side and recognised metadata")
    vocab = {s: i for i, s in enumerate(ref["tokens"])}
    ids = [-2] * (old.WIDTH - len(left)) + [vocab.get(t, -1) for t in [*left, *right]] + [-2] * (old.WIDTH - len(right))
    return torch.tensor([ids]), [features.metadata(metadata)]


def predict(stage, cache, metrics, corpus, left, right, metadata=None, mode="soft", k=5):
    bundle = torch.load(Path(stage) / "reader.pt", map_location="cpu", weights_only=True)
    if (bundle["format"] != FORMAT or bundle["gate"] != metrics["gate"] or corpus not in bundle["references"]
            or mode.removeprefix("stat-") not in ROUTES or bundle["controls"] != metrics["controls"] or not isinstance(k, int) or k < 1):
        raise ValueError("Check reader version, corpus, mode and number of suggestions")
    refs = bundle["references"]
    reference = refs[corpus]
    x, attrs = _inputs(reference, left, right, metadata or {})
    statistical = evidence.statistical(reference, x, attrs)
    scores = {name: statistical[name] for name in EXPERTS[:3]}
    only_stats = mode.startswith("stat-")
    for method in (() if only_stats else (*training.ROUTED, "specialist")):
        specialist = method == "specialist"
        info = metrics["final"][method + "-" + corpus if specialist else method]
        spec = info["recipe"]
        folder = cache / info["path"]
        if folder.parent != cache or training.check(folder, spec) != {k: v for k, v in info.items() if k != "path"}:
            raise ValueError("Unexpected expert weights")
        inventories = {key: ref["tokens"] for key, ref in refs.items() if key == corpus or not specialist}
        model = training.build(spec["method"], inventories, spec["config"])
        model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
        scores[method] = training.probabilities(model.eval(), corpus, x, "cpu")
    gate = bundle["controls"] if only_stats else bundle["gate"]
    probs, weights = evidence.route(gate, scores)[mode.removeprefix("stat-")]
    tokens = reference["tokens"]
    order = np.argsort(-probs[0], kind="stable")
    top = order[probs[0, order] >= probs[0, order[min(k, len(tokens))-1]]]
    results = [dict(token=tokens[i], score=float(probs[0, i]),
                    contributions={name: float(weights[0, j] * scores[name][0, i]) for j, name in enumerate(gate["experts"])})
               for i in top]
    return dict(corpus=corpus, arm=metrics["arm"], seed=metrics["seed"], mode=mode, unknown_neighbours=int((x == -1).sum()),
                weights=dict(zip(gate["experts"], weights[0].tolist(), strict=True)), candidates=results)
