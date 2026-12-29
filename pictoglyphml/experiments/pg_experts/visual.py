"""P147. Compare decision gates on frozen P139 image readers, locally on CPU."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn

from ..pg_context_learning.study import lock
from ..pg_extended_research.common import csv_write, json_write, sha, verify
from ..pg_full_library import pool, transfer
from ..pg_image_library import model, workflow
from ..pg_resnet_research import fit, panels, study, vision
from . import evidence

EXPERTS = ("shared", "script_hard", "script_soft", "script_top2", "retrieval")
FILES = {"gates.json", "summary.csv", "alphabets.csv", "usage.csv"}
BATCH = 128


def _sources(previous, seed):
    plan = study.load(previous)
    digest = study.binding(previous)
    readers = {}
    for arm in ("selected", "full"):
        name = f"{arm}-library-s{seed}"
        if name not in plan["jobs"]:
            raise ValueError("Choose a planned paired library seed")
        record = study.result(previous, name, digest, deep=True)
        if record is None:
            raise ValueError(f"Missing {name}. Both P139 image readers are required")
        if record["seed"] != seed or record["backbone_sha256"] != record["fit"]["sha256"]:
            raise ValueError("Inconsistent P139 model identity")
        readers[arm] = record
    code = [sha(p) for p in (__file__, evidence.__file__, vision.__file__, model.__file__, transfer.__file__)]
    key = fit.key(digest, seed, [r["reader_sha256"] for r in readers.values()], code, torch.__version__, np.__version__)
    return plan, readers, key


def _reader(previous, record):
    path = previous / record["job"] / "vision.pt"
    verify(path, record["reader_sha256"])
    saved = torch.load(path, map_location="cpu", weights_only=True)
    meta = saved["meta"]
    if (meta["format"] != vision.FORMAT or meta["reserved_test_evaluated"] is not False
            or any(record[k] != value for k, value in meta.items())):
        raise ValueError("Different P139 checkpoint metadata")
    sizes = [len(meta["tokens"][k]) for k in meta["order"]]
    net = transfer._build("resnet18", sizes, "cpu")
    net.load_state_dict(saved["encoder"])
    heads = nn.Linear(net.sign.in_features, sum(sizes))
    heads.load_state_dict(saved["experts"])
    return dict(net=net.eval(), experts=heads.eval(), centres=saved["centres"], edges=saved["edges"]), sizes, meta["calibration"]


@torch.inference_mode()
def _scores(reader, tiles):
    bundle, sizes, calibration = reader
    features = vision._encode(bundle["net"], tiles, "cpu")
    scores, router, expert, owner = vision._branches(vision._raw(bundle, features), sizes, calibration["temperatures"])
    model._decide(scores, router, calibration)
    result = dict(shared=scores["shared"], script_hard=scores["hard"], script_soft=expert * router[:, owner],
                  script_top2=scores["soft"], retrieval=scores["retrieval"], adaptive=scores["adaptive"],
                  combined=scores["combined"], chosen=scores[calibration["chosen"]])
    return {k: v.numpy() for k, v in result.items()}


def _experts(scores):
    return {k: scores[k] for k in EXPERTS}


def _calibrate(reader, calibration, seed):
    tiles, labels, scripts = calibration
    rng = np.random.default_rng(seed)
    cap = max(1, 2048 // len(reader[1]))
    ids = [rng.permutation(np.flatnonzero(scripts.numpy() == i))[:cap] for i in range(len(reader[1]))]
    ix = np.concatenate(ids)
    chunks = [_experts(_scores(reader, tiles[j])) for j in torch.as_tensor(ix).split(BATCH)]
    scores = {k: np.vstack([part[k] for part in chunks]) for k in EXPERTS}
    return evidence.fit_gate([(scores, labels[ix].numpy())]), len(ix)


def _rank(reader, gate, tiles):
    scores = _scores(reader, tiles)
    mixtures = evidence.route(gate, _experts(scores))
    scores.update({method: value[0] for method, value in mixtures.items()})
    return scores, {method: value[1] for method, value in mixtures.items()}


def _ordered(reader, gate, validation, record, pairs, prior):
    edges = reader[0]["edges"]
    if not len(pairs) or not edges:
        return []
    tiles, labels, scripts = validation
    targets, before = pairs.T
    ranks, linked = defaultdict(list), defaultdict(int)
    for start in range(0, len(targets), BATCH):
        ix = slice(start, start + BATCH)
        soft = _rank(reader, gate, tiles[targets[ix]])[0]["soft"]
        for name, weight in (("image_only", 0.), ("preceding", reader[2]["context_weight"]), ("preceding_fixed", 1.)):
            adjusted, used = vision._adjust(soft, prior[before[ix]], edges, weight)
            ranks[name].append(vision._top(adjusted))
            linked[name] += int(used.sum())
    base = np.vstack(ranks["image_only"])
    rows = []
    for method, top in ranks.items():
        row = vision._summary("P147", "ordered", method, np.vstack(top), base,
                              labels.numpy()[targets], scripts.numpy()[targets])
        rows.append(dict(reader=record["job"], links_used=linked[method], **row))
    return rows


def _evaluate(reader, gate, validation, record, pairs):
    tiles, labels, scripts = validation
    tops, routing = defaultdict(list), defaultdict(list)
    for batch in tiles.split(BATCH):
        scores, weights = _rank(reader, gate, batch)
        for key, probabilities in scores.items():
            tops[key].append(vision._top(probabilities))
        for key, w in weights.items():
            routing[key].append(w)
    tips = {k: np.vstack(v) for k, v in tops.items()}
    used = {k: np.vstack(v) for k, v in routing.items()}
    y, s = labels.numpy(), scripts.numpy()
    summary, detail, usage = [], [], []
    for i, name in enumerate(["images", *record["order"]]):
        mask = slice(None) if not i else s == i - 1
        for method, top in tips.items():
            row = vision._summary("P147", name, method, top[mask], tips["chosen"][mask], y[mask], s[mask])
            (detail if i else summary).append(dict(reader=record["job"], **row))
        for method, weights in used.items():
            usage.append(dict(reader=record["job"], dataset=name, method=method,
                              **dict(zip(EXPERTS, weights[mask].mean(0), strict=True))))
    summary.extend(_ordered(reader, gate, validation, record, pairs, tips["chosen"][:, 0]))
    return summary, detail, usage


def _images(plan, readers):
    folder = Path(plan["source"]) / "pool"
    panels.pinned(folder, plan["receipts"]["pool"], "labelled.npz", "labels.json")
    splits, info = pool.load_labels(folder)
    order = list(info["names"])
    if (info["reserved_test_evaluated"] is not False or set(splits) != {"train", "calibration", "validation"}
            or any(r["order"] != order or r["tokens"] != info["tokens"] for r in readers.values())):
        raise ValueError("The paired image vocabulary or development scope changed")
    sizes = [len(info["tokens"][key]) for key in order]
    result = []
    for split in ("calibration", "validation"):
        panel = model._panel(splits[split], order, sizes)
        if any(len(panel[0]) != r["n_" + split] for r in readers.values()):
            raise ValueError("Unexpected P139 panel size")
        result.append(panel)
    previous = Path(plan["output"])
    panels.check(previous / "panels", panels.FILES, sha(previous / "plan.json"))
    info["records"] = panels.read(previous / "panels/order.json")
    pairs = vision._ordered(splits, info, order)["validation"]
    if any(len(pairs) != r["n_ordered"]["validation"] for r in readers.values()):
        raise ValueError("Unexpected P139 reading order")
    return *result, pairs


def _compare(previous, plan, readers, stage, seed):
    calibration, validation, pairs = _images(plan, readers)
    gates, summary, details, usage = {}, [], [], []
    for arm, record in readers.items():
        print(f"P147 · {record['job']} · {len(validation[0]):,} validation crops", flush=True)
        reader = _reader(previous, record)
        gate, count = _calibrate(reader, calibration, seed)
        rows, breakdown, averages = _evaluate(reader, gate, validation, record, pairs)
        gates[arm] = dict(gate=gate, calibration_rows=count, reader_sha256=record["reader_sha256"],
                          paired_crops=len(pairs), context_weight=reader[2]["context_weight"],
                          context_available=any(r["dataset"] == "ordered" for r in rows))
        summary.extend(rows)
        details.extend(breakdown)
        usage.extend(averages)
    for filename, rows in (("summary.csv", summary), ("alphabets.csv", details), ("usage.csv", usage)):
        csv_write(stage / filename, rows, list(rows[0]) + (["links_used"] if filename == "summary.csv" else []))
    json_write(stage / "gates.json", dict(seed=seed, arms=gates, experts=EXPERTS, reserved_test_evaluated=False))


def run(previous, output, seed=119, image=None, arm="full", method="soft"):
    plan, readers, key = _sources(previous, seed)
    workflow._check_paths(Path(plan["root"]), output, previous)
    with lock(output.parent / f".{output.name}.lock"):
        if not workflow._verified(output, FILES, key):
            if image is not None:
                raise ValueError("Run the paired comparison before using the saved gate")
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                stage = Path(tmp)
                _compare(previous, plan, readers, stage, seed)
                if _sources(previous, seed)[2] != key:
                    raise ValueError("Reader inputs changed")
                workflow._publish(stage, output, FILES, key, dict(device="cpu"))
    if image is None:
        print(output / "summary.csv")
        return
    from ..pg_resnet_research.__main__ import tile
    record = readers[arm]
    gate = panels.read(output / "gates.json")["arms"][arm]["gate"]
    scores, weights = _rank(_reader(previous, record), gate, model._tiles(tile(image)))
    vocab = [(name, token) for name in record["order"] for token in record["tokens"][name]]
    p = scores[method][0]
    candidates = [dict(script=vocab[i][0], token=vocab[i][1], score=float(p[i]))
                  for i in np.argsort(-p, kind="stable")[:5] if p[i] > 0]
    return dict(reader=record["job"], method=method, candidates=candidates,
                weights=dict(zip(EXPERTS, weights[method][0].tolist(), strict=True)))


def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(119, 17, 42), default=119)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--arm", choices=("selected", "full"), default="full")
    parser.add_argument("--method", choices=("soft", "hard", "top2", "static", "equal"), default="soft")
    args = parser.parse_args()
    result = run(**vars(args))
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
