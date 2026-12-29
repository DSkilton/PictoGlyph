"""Recover the exact P123 training subsets without rescanning the whole library."""
import json
from pathlib import Path

import numpy as np

from tools import image_controls
from ..pg_extended_research.common import json_write, sha, verify
from ..pg_full_library import pool, workflow as library
from ..pg_image_library import workflow as original
from . import vision

FILES = {"indices.json", "order.json"}


def read(path):
    return json.loads(original._file(path).read_bytes())


def check(folder, required, digest):
    if not original._verified(folder, required, digest):
        raise ValueError(f"Missing verified results in {folder}")
    return sha(folder / "receipt.json")


def verify_inputs(early, source, root):
    first = original.load_plan(early)
    late = library.load(source)
    if (first["root"] != late["root"] or late["root"] != str(root) or not first["sequence"]
            or not first["resnet18"] or first["library"] != late["library"] or late["device"] != "cuda"
            or image_controls._inputs(first) != image_controls._inputs(late) or late["seed"] != 119):
        raise ValueError("Expected the paired P123 and P131 local image batch with its sequence models")
    print("Checking P123, P125 and both completed P128 checkpoints", flush=True)
    before, after = sha(early / "plan.json"), sha(source / "plan.json")
    receipts = {k: check(early / k, original.requirements(first), before) for k in original.ARMS}
    receipts["sequence"] = check(early / "sequence", original.SEQUENCE, before)
    receipts["pool"] = check(source / "pool", pool.REQUIRED, after)
    for key in library.names("resnet18"):
        receipts[key] = check(source / key, library.MODEL, library.binding(source))
        metrics = read(source / key / "metrics.json")
        if (metrics["reserved_test_evaluated"] or metrics["seed"] != late["seed"] or metrics["arch"] != "resnet18"
                or metrics["epochs"] != late["epochs"] or metrics["passes"] != (late["passes"] if key == "resnet18" else 0)):
            raise ValueError("P128 settings changed")
    return dict(previous_sha256=before, source_sha256=after, receipts=receipts,
                epochs=late["epochs"], original_passes=late["passes"])


def pinned(folder, digest, *files):
    verify(original._file(folder / "receipt.json"), digest)
    record = read(folder / "receipt.json")
    for filename in files:
        verify(original._file(folder / filename), record["files"][filename])
    return record["files"]


def indices(early, source, splits, info):
    full = read(early / "full/sources.json")
    selected = read(early / "selected/sources.json")
    if (full.pop("panel_sha256") != selected.pop("panel_sha256") or full != info
            or list(full["names"]) != list(info["names"]) or selected["tokens"] != info["tokens"]
            or info["reserved_test_evaluated"] or selected["reserved_test_evaluated"]):
        raise ValueError("P123 and P125 labelled inputs or validation panels disagree")
    image_controls._training_rows(early / "full", source / "pool", info, splits)
    result = {}
    labels = np.load(early / "selected/gallery_labels.npy", allow_pickle=False)
    with (early / "full/gallery.jsonl").open() as all_rows, (early / "selected/gallery.jsonl").open() as subset:
        wanted = json.loads(next(subset, "null"))
        start = offset = 0
        for key in info["names"]:
            ix = []
            _, y = splits["train"][key]
            for i in range(len(y)):
                row = json.loads(next(all_rows))
                if row == wanted:
                    ix.append(i)
                    wanted = json.loads(next(subset, "null"))
            if (not ix or len(ix) != selected["counts"]["train"][key]
                    or not np.array_equal(labels[start:start+len(ix)], y[ix] + offset)):
                raise ValueError(f"Prior selected training identities or labels differ for {key}")
            result[key] = ix
            start += len(ix)
            offset += len(info["tokens"][key])
        if wanted is not None or next(all_rows, None) or start != len(labels):
            raise ValueError("Invalid selected gallery length")
    return result


def prepare(stage, early, source, root):
    splits, info = pool.load_labels(source / "pool")
    chosen = indices(early, source, splits, info)
    data_root = original._library(root, Path(read(source / "plan.json")["library"]))
    restored = vision.restore_latin(splits, info, data_root)
    json_write(stage / "indices.json", chosen)
    json_write(stage / "order.json", restored.get("records", {}))
    print(f"Verified {sum(map(len, chosen.values())):,} selected and {sum(info['counts']['train'].values()):,} full training crops", flush=True)


def load(output, plan, arm):
    folder = Path(plan["source"]) / "pool"
    pinned(folder, plan["receipts"]["pool"], "labelled.npz", "labels.json")
    splits, info = pool.load_labels(folder)
    info["records"] = read(output / "panels/order.json")
    if arm == "selected":
        chosen = read(output / "panels/indices.json")
        for key, ix in chosen.items():
            x, y = splits["train"][key]
            splits["train"][key] = x[ix], y[ix]
            info["counts"]["train"][key] = len(ix)
            records = info["records"].get("train", {})
            if key in records:
                records[key] = [records[key][i] for i in ix]
    elif arm != "full":
        raise ValueError("Unknown training arm")
    return splits, info
