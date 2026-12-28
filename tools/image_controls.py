"""Match verified Image Lab scratch weights to full-library supervised controls."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch

from pictoglyphml.experiments.pg_extended_research.common import sha, verify
from pictoglyphml.experiments.pg_full_library import pool, workflow as library
from pictoglyphml.experiments.pg_image_library import workflow as original

CONTROLS = {"cnn": ("model.pt", "scratch"), "residual": ("residual.pt", "model"), "resnet18": ("resnet18.pt", "model")}


def _inputs(plan):
    sources = plan["sources"]
    pins = {name: value for name, value in sources["pins"].items() if name != "registry"}
    return plan["device"], plan["panel"], plan["epochs"], sources["selected"], pins


def _training_rows(full, folder, info, splits):
    labels = np.load(full / "gallery_labels.npy", mmap_mode="r", allow_pickle=False)
    tiles = pool.mmap(folder)
    count = sum(info["counts"]["train"].values())
    if labels.shape != (count,) or labels.dtype != np.int64 or count > len(tiles):
        raise ValueError("Invalid full training count or label encoding")
    uri = (folder / "index.sqlite3").as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db, (full / "gallery.jsonl").open(encoding="utf-8") as gallery:
        index = db.execute("SELECT i,source,n,sha,collection,path,member FROM images WHERE i < ? ORDER BY i", (count,))
        start = offset = 0
        for key in info["names"]:
            tokens = info["tokens"][key]
            x, y = splits["train"][key]
            end = start + len(x)
            if (len(x) != info["counts"]["train"][key] or x.dtype != np.uint8
                    or not np.array_equal(tiles[start:end], x) or not np.array_equal(labels[start:end], y + offset)):
                raise ValueError(f"Images or labels differ in the training panel for {key}")
            for i, label in enumerate(y, start + 1):
                row = json.loads(next(gallery, "null"))
                if not row or row["route"] != key or row["token"] != tokens[label]:
                    raise ValueError(f"Training gallery order differs at {i}")
                expected = (i - 1, "labelled", i, row["sha256"], key, row["archive"], row["member"])
                if next(index, None) != expected:
                    raise ValueError(f"Training source identity differs at {i}")
            start, offset = end, offset + len(tokens)
        if next(gallery, None) is not None or next(index, None) is not None or start != count:
            raise ValueError("Training gallery length differs")
    return count


def load_control(prior: Path, output: Path, arch: str):
    """Reuse a completed full scratch fit only. The worker verifies the entire pool before calling."""
    if arch not in CONTROLS or not prior.exists():
        return None
    before, now = original.load_plan(prior), library.load(output)
    if (_inputs(before) != _inputs(now) or before["environment"] != original.environment()
            or now["environment"] != library.environment() or (arch == "resnet18" and not before["resnet18"])):
        return None
    full, folder = prior / "full", output / "pool"
    plan_sha = sha(prior / "plan.json")
    if not original._verified(full, original.requirements(before), plan_sha):
        if (prior / "result").exists():
            raise ValueError("Prior report is missing its full models")
        return None
    library.binding(output)
    current = json.loads((folder / "receipt.json").read_bytes())
    for name in ("labels.json", "labelled.npz", "index.sqlite3"):
        verify(original._file(folder / name), current["files"][name])
    splits, info = pool.load_labels(folder)
    sources = json.loads((full / "sources.json").read_bytes())
    sources.pop("panel_sha256")
    metrics = json.loads((full / "metrics.json").read_bytes())
    if metrics["seed"] != now["seed"]:
        return None
    if (sources != info or list(sources["names"]) != list(info["names"]) or info["reserved_test_evaluated"]
            or metrics["reserved_test_evaluated"] or metrics["epochs"] != before["epochs"]
            or metrics["order"] != list(info["names"]) or metrics["tokens"] != info["tokens"]):
        raise ValueError("Inconsistent labelled panels, vocabularies or model settings")
    count = _training_rows(full, folder, info, splits)
    if count != metrics["n_train"]:
        raise ValueError("Prior training count differs")
    filename, tensor_key = CONTROLS[arch]
    checkpoint = full / filename
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if arch == "cnn":
        if state["result"] != metrics:
            raise ValueError("Scratch checkpoint disagrees with saved metrics")
    elif any(state[k] != metrics[k] for k in ("epochs", "seed", "order", "tokens", "reserved_test_evaluated")):
        raise ValueError("Residual checkpoint disagrees with training plan")
    receipt = full / "receipt.json"
    digest = json.loads(receipt.read_bytes())["files"][filename]
    verify(checkpoint, digest)
    evidence = dict(arch=arch, checkpoint=str(checkpoint), tensor_key=tensor_key, checkpoint_sha256=digest,
                    plan_sha256=plan_sha, receipt_sha256=sha(receipt), epochs=now["epochs"], seed=now["seed"], n_train=count)
    return state[tensor_key], evidence
