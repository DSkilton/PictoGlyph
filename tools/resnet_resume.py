"""Finish the matched seed-17 reader from a pinned, final ResNet checkpoint."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

from pictoglyphml.experiments.pg_extended_research.common import json_write, sha, verify
from pictoglyphml.experiments.pg_full_library import transfer, workflow as library
from pictoglyphml.experiments.pg_image_library import model, workflow
from pictoglyphml.experiments.pg_resnet_research import fit, panels, study, vision

NAME = "full-matched-s17"
BATCH = 16
EPOCHS = 24
MODULE = "tools.resnet_resume"


def check_plan(output, expected=None):
    plan = study.load(output, expected)
    if (plan["environment"] != study.environment() or plan["output"] != str(output)
            or plan["epochs"] != EPOCHS or plan["reserved_test_evaluated"] is not False):
        raise ValueError("Use the original 24-epoch environment, development panel and plan")
    return plan


def checkpoint(output, plan, device="cuda"):
    audit = panels.read(output / "pool/audit.json")
    raw = panels.pinned(Path(plan["source"]) / "pool", plan["receipts"]["pool"])
    inputs = (raw["labelled.npz"], raw["labels.json"], sha(output / "panels/indices.json"))
    identity = fit.key("resnet18", plan["jobs"][NAME], inputs, fit._version(plan), EPOCHS,
                       audit["total"], device, None, None)
    folder = output.parent / "resnet-fits-p133" / f".resume-{identity}"
    if folder.parent.is_symlink() or folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Missing original checkpoint folder or unexpected link in {folder}")
    index = panels.read(folder / "progress.json")
    cursor = index["cursor"]
    if (type(index["slot"]) is not int or index["slot"] not in (0, 1) or cursor["phase"] != "supervised"
            or cursor["epoch"] != EPOCHS or cursor["exposures"] != audit["total"] or len(cursor["history"]) != 1):
        raise ValueError("Expected a complete supervised epoch 24 after one matched pretraining pass")
    path = workflow._file(folder / f"state-{index['slot']}.pt")
    verify(path, index["sha256"])
    return path, index["sha256"]


@contextmanager
def evaluation_batches(batch):
    """Only the dedicated evaluation process uses this adapter to the pinned batch function."""
    original = transfer._batch

    def limited(arch, device):
        size = original(arch, device)
        return min(batch, size) if arch == "resnet18" else size

    try:
        transfer._batch = limited
        yield
    finally:
        transfer._batch = original


def restore(path, digest, splits, info, n, device):
    if info["reserved_test_evaluated"] is not False or set(splits) != {"train", "calibration", "validation"}:
        raise ValueError("Expected the original development splits")
    order = list(info["names"])
    sizes = [len(info["tokens"][k]) for k in order]
    train, cal, val = (model._panel(splits[k], order, sizes, k == "train") for k in ("train", "calibration", "validation"))
    result = dict(arch="resnet18", order=order, tokens=info["tokens"], names=info["names"], seed=17, epochs=EPOCHS,
                  passes=1, n_train=len(train[0]), n_calibration=len(cal[0]), n_unlabelled=n, exposures=n,
                  primary="shared", reserved_test_evaluated=False)
    config = dict(result, version=1, device=device, window=transfer.WINDOW, panels=transfer._panel_digest((train, cal, val)))
    index = panels.read(path.parent / "progress.json")
    if path.name != f"state-{index['slot']}.pt" or index["sha256"] != digest:
        raise ValueError("Checkpoint changed after submission")
    state = transfer._Progress(path.parent, config).load()
    if not state or state["cursor"]["phase"] != "supervised" or state["cursor"]["epoch"] != EPOCHS:
        raise ValueError("No complete epoch-24 state. Refusing to train")
    net = transfer._build("resnet18", sizes, device)
    net.load_state_dict(state["net"], strict=True)
    result["denoising_loss"] = state["cursor"]["history"]
    del state, train
    return net.eval(), cal, val, result


def frozen_model(path, evidence, splits, info, audit, worker, device):
    n = audit["total"]
    key = fit.key(path.parent.name, evidence)
    count = sum(info["counts"]["train"].values())
    if count != audit["kept"]["labelled"]:
        raise ValueError("Full labelled panel changed")
    batch = min(transfer._batch("resnet18", device), max(16, count // 12))
    name = f"resnet18-full-matched-n{count}-pre{n}x1-s17-e24-AdamW-lr0.003-b{batch}-eval{BATCH}-{key[:20]}"
    folder = path.parent.parent / name
    with study.lock(folder.parent / f".{key}.lock"):
        if not workflow._verified(folder, library.MODEL, key):
            net, cal, val, result = restore(path, evidence["checkpoint_sha256"], splits, info, n, device)
            print(f"Frozen ResNet at epoch 24/24 · evaluating in batches of {BATCH}", flush=True)
            with evaluation_batches(BATCH):
                bundle = transfer._single(net, cal, val, result, device)
            result.update(result["metrics"]["shared"], recovery=evidence)
            if result["n"] != len(val[0]):
                raise ValueError("Validation panel incomplete")
            with TemporaryDirectory(dir=folder.parent) as tmp:
                stage = Path(tmp)
                torch.save(bundle, stage / "model.pt")
                model._json(stage / "metrics.json", result)
                verify(path, evidence["checkpoint_sha256"])
                workflow._publish(stage, folder, library.MODEL, key, worker)
        metrics = panels.read(folder / "metrics.json")
        if metrics["recovery"] != evidence:
            raise ValueError("Different checkpoint or evaluation settings")
    return folder, metrics


def evaluate(output, plan, path, evidence, stage, worker, device):
    splits, info = panels.load(output, plan, "full")
    audit = panels.read(output / "pool/audit.json")
    folder, metrics = frozen_model(path, evidence, splits, info, audit, worker, device)
    digest = sha(folder / "model.pt")
    with evaluation_batches(BATCH):
        reader = vision.run(folder, splits, info, stage, device, seed=17)
    if reader["backbone_sha256"] != digest or reader["n_validation"] != metrics["n"]:
        raise ValueError("Different reader weights or validation rows")
    scores = {k: metrics[k] for k in ("n", "top1", "top3", "equal_script_top1")}
    reader["rows"].insert(0, dict(scores, phase="P133", dataset="images", method="backbone", control_top1=None))
    settings = {k: metrics[k] for k in ("arch", "seed", "epochs", "passes", "exposures", "n_train", "reserved_test_evaluated")}
    return dict(reader, recovery=evidence, reader_reused=False, fit=dict(settings, path=str(folder), sha256=digest, reused=True))


def execute(output, failed, expected, binding, state_sha, code):
    verify(__file__, code)
    plan = check_plan(output, expected)
    if os.getenv("GPUQ_VALIDATION_BATCH_SIZE") != str(BATCH):
        raise ValueError("Missing or wrong queue validation batch")
    worker = study.gpuq.cuda_worker()
    torch.set_num_threads(1)
    with study.lock(output / f".{NAME}.lock"):
        if study.binding(output, deep=True) != binding:
            raise ValueError("Different study inputs")
        if study.result(output, NAME, binding, deep=True) is not None:
            return
        path, digest = checkpoint(output, plan)
        if digest != state_sha:
            raise ValueError("Checkpoint changed after submission")
        evidence = dict(original_job=failed, checkpoint_sha256=digest, worker_sha256=code, validation_batch=BATCH,
                        plan_sha256=expected, binding=binding, epoch=EPOCHS, backbone_updates=0)
        worker.update(recovery=evidence)
        with TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp)
            data = evaluate(output, plan, path, evidence, stage, worker, "cuda")
            verify(__file__, code)
            if (plan != check_plan(output, expected) or study.binding(output, deep=True) != binding
                    or checkpoint(output, plan) != (path, digest)):
                raise ValueError("Changed recovery inputs")
            worker["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            json_write(stage / "metrics.json", dict(data, job=NAME, reader_sha256=sha(stage / "vision.pt"), worker=worker))
            workflow._publish(stage, output / NAME, study.VISION, fit.key(binding, NAME), worker)
    study.refresh(output, plan, binding)


def submit(queue, output, failed):
    with study.lock(output / ".submit.lock"):
        plan = check_plan(output)
        binding = study.binding(output, deep=True)
        results = study.refresh(output, plan, binding, deep=True)
        if set(plan["jobs"]) - set(results) - {NAME}:
            raise ValueError("Other P132–139 results are missing. Inspect the original study")
        tickets = panels.read(output / "jobs.json")
        old = tickets[NAME]
        state = study.gpuq._state(queue, old)
        first = dict(id=failed, key=f"pg139-{binding[:32]}-{NAME}-1")
        if study.gpuq._state(queue, first) != "FAILED" or failed not in [old["id"], *old["earlier"]]:
            raise ValueError("Original failed ticket does not match this study, queue and seed")
        if NAME in results:
            if state in {"RUNNING", "QUEUED"}:
                return old
            print("All ResNet results already verified. Skipping recovery.")
            return None
        path, digest = checkpoint(output, plan)
        print(f"Verified final checkpoint {path} · {digest}", flush=True)
        code, expected = sha(__file__), sha(output / "plan.json")
        prefix = "pg139-eval-" + fit.key(binding, digest, code, failed, BATCH)[:40]
        if state in {"RUNNING", "QUEUED"}:
            if old["key"] != f"{prefix}-{old['attempt']}":
                raise ValueError("Another recovery is already in progress")
            return old
        if state not in study.gpuq.FAILED:
            raise ValueError("Result missing for successful job. Check its receipt")
        attempt = old["attempt"] + 1
        key = f"{prefix}-{attempt}"
        command = [sys.executable, "-B", "-u", "-m", MODULE, str(output), str(failed), expected, binding, digest, code]
        job = queue.submit("pictoglyph", command, cwd=study.ROOT, key=key, target="0", min_free_mib=8192,
                           name=f"P133–139 {NAME} resume epoch 24 · evaluation {BATCH}", validation_batch=BATCH)
        tickets[NAME] = dict(id=job, key=key, attempt=attempt, earlier=[*old["earlier"], old["id"]],
                             log=str(queue.logs / f"{job}.log"))
        json_write(output / "jobs.json", tickets)
        return tickets[NAME]


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("failed", type=int)
    for field in ("expected", "binding", "state_sha", "code"):
        parser.add_argument(field)
    execute(**vars(parser.parse_args()))
