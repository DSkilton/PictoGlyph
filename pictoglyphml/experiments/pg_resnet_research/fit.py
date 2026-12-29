"""P133. Keep data diversity and pretraining compute as separate comparisons."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from tools import image_worker
from ..pg_context_learning.study import lock
from ..pg_extended_research.common import json_write, sha
from ..pg_full_library import pool, transfer, workflow as library
from ..pg_image_library import workflow as original
from . import panels


def key(*items):
    return sha256(json.dumps(items, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def matrix(original_passes):
    jobs = {"P138": dict(arm="both", recipe="sequence", seed=138, passes=0),
            "full-legacy-s119": dict(arm="full", recipe="legacy", seed=119, passes=original_passes)}
    for seed in (119, 17, 42):
        for recipe, passes in (("labels", 0), ("library", 1), ("matched", 1)):
            for arm in ("selected", "full"):
                jobs[f"{arm}-{recipe}-s{seed}"] = dict(arm=arm, recipe=recipe, seed=seed, passes=passes)
    for arm in ("selected", "full"):
        jobs[f"{arm}-deep-s119"] = dict(arm=arm, recipe="deep", seed=119, passes=4)
    return jobs


@contextmanager
def pretraining(folder, splits, spec, audit):
    if not spec["passes"]:
        yield None
        return
    images = pool.mmap(folder)
    labelled = audit["kept"]["labelled"]
    arrays = [x for x, _ in splits["train"].values()]
    count = sum(map(len, arrays))
    total = len(images) - labelled + count
    if not 0 < count <= labelled <= len(images) or (spec["arm"] == "full" and count != labelled):
        raise ValueError("Pretraining panel and labelled data disagree")
    if spec["recipe"] != "matched" and count == labelled:
        yield images
        return
    with tempfile.TemporaryFile(dir=folder.parent) as file:
        data = np.memmap(file, mode="w+", dtype=np.uint8, shape=(total, pool.SIZE))
        i = 0
        for x in arrays:
            data[i:i+len(x)] = x
            i += len(x)
        if spec["recipe"] == "matched":
            rng = np.random.default_rng(spec["seed"])
            while i < total:
                ix = rng.permutation(count)[:total-i]
                data[i:i+len(ix)] = data[ix]
                i += len(ix)
        else:
            data[i:] = images[labelled:]
        data.flush()
        yield data


def _rewrap(plan, splits, info, stage, device):
    previous = Path(plan["previous"]) / "selected"
    path = previous / "resnet18.pt"
    files = panels.pinned(previous, plan["receipts"]["selected"], path.name)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["order"] != list(info["names"]) or state["tokens"] != info["tokens"]
            or state["reserved_test_evaluated"] or state["epochs"] != plan["epochs"] or state["seed"] != 119):
        raise ValueError("Selected Image Lab checkpoint is incompatible")
    evidence = dict(checkpoint=str(path), checkpoint_sha256=files[path.name], plan_sha256=plan["previous_sha256"])
    settings = dict(epochs=plan["epochs"], seed=119, passes=0)
    image_worker.reuse("resnet18", state["model"], evidence, settings, [], splits, info, stage, device, None)


def _version(plan):
    env = plan["environment"]
    training = {"model.py", "residual.py", "transfer.py", "fit.py", "panels.py"}
    files = {path: v for path, v in env["code"].items() if Path(path).name in training}
    return key(env["python"], env["packages"], env["tools"], files)


def _source(plan, spec, pool_sha):
    if spec["arm"] == "full" and spec["seed"] == 119:
        if spec["recipe"] == "labels":
            return "resnet18-control"
        if spec["recipe"] == "legacy":
            return "resnet18"
        if spec["passes"] == plan["original_passes"] and spec["recipe"] != "matched":
            files = panels.pinned(Path(plan["source"]) / "pool", plan["receipts"]["pool"])
            if files["tiles.u8"] == pool_sha:
                return "resnet18"
    return None


def backbone(output, plan, spec, splits, info, audit, worker, device):
    folder = output / "pool"
    pool_sha = panels.read(folder / "receipt.json")["files"]["tiles.u8"]
    prior = _source(plan, spec, pool_sha)
    count = sum(info["counts"]["train"].values())
    seed, passes = spec["seed"], spec["passes"]
    epochs = plan["epochs"]
    n = audit["total"] - audit["kept"]["labelled"] + count if passes else 0
    reuse = True
    if prior:
        path = Path(plan["source"]) / prior
        panels.pinned(path, plan["receipts"][prior], "model.pt", "metrics.json")
        if passes:
            n = audit["source_total"]
    else:
        cache = output.parent / "resnet-fits-p133"
        if cache.is_symlink():
            raise ValueError("Unexpected linked fit cache")
        cache.mkdir(mode=0o700, exist_ok=True)
        raw = panels.pinned(Path(plan["source"]) / "pool", plan["receipts"]["pool"])
        inputs = (raw["labelled.npz"], raw["labels.json"], sha(output / "panels/indices.json"))
        rewrap = spec["recipe"] == "labels" and seed == 119
        identity = key("resnet18", spec, inputs, _version(plan), epochs, n, device,
                       plan["receipts"]["selected"] if rewrap else None,
                       pool_sha if spec["recipe"] in ("library", "deep") else None)
        batch = min(transfer._batch("resnet18", device), max(16, count//12))
        name = f"resnet18-{spec['arm']}-{spec['recipe']}-n{count}-pre{n}x{passes}-s{seed}-e{epochs}-AdamW-lr0.003-b{batch}-{identity[:20]}"
        path = cache / name
        with lock(cache / f".{identity}.lock"):
            if not original._verified(path, library.MODEL, identity):
                with tempfile.TemporaryDirectory(dir=cache) as tmp:
                    stage = Path(tmp)
                    if rewrap:
                        _rewrap(plan, splits, info, stage, device)
                    else:
                        reuse = False
                        with pretraining(folder, splits, spec, audit) as images:
                            transfer.run("resnet18", images, splits, info, stage, device, epochs=epochs, seed=seed,
                                         passes=passes, resume_dir=cache / f".resume-{identity}")
                    original._publish(stage, path, library.MODEL, identity, worker)
    metrics = panels.read(path / "metrics.json")
    expected = dict(n_train=count, seed=seed, epochs=epochs, passes=passes, exposures=n*passes,
                    arch="resnet18", reserved_test_evaluated=False)
    if any(metrics[k] != v for k, v in expected.items()):
        raise ValueError("ResNet-18 weights disagree with the requested schedule")
    print(f"P133 · {'reused' if reuse else 'trained'} · {path.name}", flush=True)
    return dict(path=str(path), sha256=sha(path / "model.pt"), reused=reuse, **expected)


def evaluate(output, plan, spec, audit, stage, worker, device):
    from . import vision
    splits, info = panels.load(output, plan, spec["arm"])
    fit = backbone(output, plan, spec, splits, info, audit, worker, device)
    path = Path(fit["path"])
    cache = output.parent / "resnet-readers-p139"
    if cache.is_symlink():
        raise ValueError("Unexpected linked reader cache")
    cache.mkdir(mode=0o700, exist_ok=True)
    inputs = panels.pinned(Path(plan["source"]) / "pool", plan["receipts"]["pool"])
    identity = key(_version(plan), sha(vision.__file__), fit["sha256"], inputs["labelled.npz"], inputs["labels.json"],
                   sha(output / "panels/order.json"), sha(output / "panels/indices.json"), spec["arm"], spec["seed"], device)
    reader = cache / f"resnet18-{spec['arm']}-s{spec['seed']}-weights-{fit['sha256'][:16]}-{identity[:20]}"
    files = {"vision.pt", "alphabets.csv", "decisions.csv"}
    with lock(cache / f".{identity}.lock"):
        hit = original._verified(reader, files | {"evaluation.json"}, identity)
        if not hit:
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                folder = Path(tmp)
                result = vision.run(path, splits, info, folder, device, seed=spec["seed"])
                json_write(folder / "evaluation.json", result)
                original._publish(folder, reader, files | {"evaluation.json"}, identity, worker)
        else:
            print(f"P134–137 · reusing {reader.name}", flush=True)
        result = panels.read(reader / "evaluation.json")
        for name in files:
            shutil.copyfile(reader / name, stage / name)
        result.update(reader_reused=hit, reader_cache=str(reader))
    if result["backbone_sha256"] != fit["sha256"]:
        raise ValueError("Reader used different weights")
    scores = panels.read(path / "metrics.json")["metrics"]["shared"]
    row = {k: scores[k] for k in ("n", "top1", "top3", "equal_script_top1")}
    result["rows"].insert(0, dict(row, phase="P133", dataset="images", method="backbone", control_top1=None))
    return dict(result, fit=fit)
