"""Reuse verified label-only fits while leaving the original study and its pinned workers intact."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from pictoglyphml.experiments.pg_full_library import pool, transfer, workflow as study
from pictoglyphml.experiments.pg_image_library import model, workflow as original
from pictoglyphml.experiments.pg_extended_research.common import sha
from tools import image_controls

MODULE = "tools.image_worker"
REUSABLE = frozenset(image_controls.CONTROLS)


def implementation():
    return sha256((sha(Path(__file__)) + sha(Path(image_controls.__file__))).encode()).hexdigest()


class BatchQueue:
    """Keep the normal queue keys, locks, receipts and retry policy. Pin the additional worker inputs."""

    def __init__(self, queue, prior):
        self.queue = queue
        self.extra = ["--prior", str(prior), "--prior-sha256", sha(prior / "plan.json"), "--worker-sha256", implementation()]

    def __getattr__(self, name):
        return getattr(self.queue, name)

    def submit(self, project, command, **kwargs):
        command = list(command)
        if command[command.index("--arch") + 1] in REUSABLE:
            command[command.index(study.__package__)] = MODULE
            command.extend(self.extra)
        return self.queue.submit(project, command, **kwargs)


def cnn_bundle(net, baseline, train, calibration, validation, sizes, result, stage, device):
    x, y, scripts = train
    with torch.no_grad():
        vectors = torch.cat([net.encoder(model._float(batch, device)).cpu() for batch in x.split(512)])
    gallery = F.normalize(vectors, dim=1)
    np.save(stage / "gallery.npy", gallery.numpy(), allow_pickle=False)
    np.save(stage / "gallery_labels.npy", y.numpy(), allow_pickle=False)
    experts = model._specialists(vectors, y, scripts, sizes, device, result["epochs"], result["seed"])
    bundle = dict(backbone="shared", scratch=baseline, shared=net, experts=experts,
                  pixels=model._centres(x.flatten(1), y, sum(sizes)).to(device),
                  centres=model._centres(gallery, y, sum(sizes)).to(device))
    with torch.inference_mode():
        calibrated, chosen = model._calibrate(bundle, calibration, sizes, device)
        metrics, diagnostics = model._metrics(bundle, validation, result["order"], sizes, calibrated, device)
    result.update(backbone="shared", calibration=calibrated, methods=list(model.METHODS), metrics=metrics,
                  diagnostics=diagnostics, chosen=chosen)
    return dict(result=result, shared=net.cpu().state_dict(), scratch=baseline.cpu().state_dict(),
                experts=experts.cpu().state_dict(), pixels=bundle["pixels"].cpu(), centres=bundle["centres"].cpu())


def reuse(arch, weights, source, plan, images, splits, info, stage, device, resume_dir):
    if arch not in REUSABLE or info.get("reserved_test_evaluated") or set(splits) != {"train", "calibration", "validation"}:
        raise ValueError("Expected a compatible development control")
    order = list(info["names"])
    sizes = [len(info["tokens"][key]) for key in order]
    if len(order) < 2 or min(sizes) < 1 or any(len(set(info["tokens"][key])) != n for key, n in zip(order, sizes)):
        raise ValueError("Invalid alphabets")
    train, cal, val = [model._panel(splits[k], order, sizes, k == "train") for k in ("train", "calibration", "validation")]
    baseline = transfer._build(arch, sizes, device)
    baseline.load_state_dict(weights, strict=True)
    baseline.eval()
    passes = plan["passes"] if arch == "cnn" else 0
    result = dict(arch=arch, order=order, tokens=info["tokens"], names=info["names"], seed=plan["seed"],
                  epochs=plan["epochs"], passes=passes, n_train=len(train[0]), n_calibration=len(cal[0]),
                  n_unlabelled=len(images), exposures=passes*len(images), primary="shared", reserved_test_evaluated=False)
    if arch == "cnn":
        config = dict(**result, version=1, device=str(device), window=transfer.WINDOW, panels=transfer._panel_digest((train, cal, val)))
        progress = transfer._Progress(resume_dir, config)
        state = progress.load()
        torch.manual_seed(plan["seed"])
        net = transfer._build(arch, sizes, device)
        replay = state is not None and state["cursor"]["phase"] == "supervised"
        history = state["cursor"]["history"] if replay else transfer._pretrain(net, images, (cal, val), progress, state)
        result["denoising_loss"] = history
        net = transfer._supervise(net, train, history, progress, state if replay else None)
        checkpoint = cnn_bundle(net, baseline, train, cal, val, sizes, result, stage, device)
    else:
        result["denoising_loss"] = []
        checkpoint = transfer._single(baseline, cal, val, result, device)
    result.update(result["metrics"]["shared"], reused_control=source)
    if result["n"] != sum(info["counts"]["validation"].values()) or result["n_train"] != sum(info["counts"]["train"].values()):
        raise ValueError("Mismatched panel sizes")
    torch.save(checkpoint, stage / "model.pt")
    model._json(stage / "metrics.json", result)


def before_fit(output, arch, expected, digest, prior, prior_sha, code, device="cuda"):
    plan = study.load(output, expected)
    if (device != plan["device"] or arch not in REUSABLE or study.environment() != plan["environment"]
            or code != implementation() or prior.parent != output.parent):
        raise ValueError("Study, implementation or device changed")
    worker = study.gpuq.cuda_worker() if device == "cuda" else dict(device="cpu")
    key = "cnn" if arch == "cnn" else arch + "-control"
    with study.lock(output / f".{arch}.lock"):
        if study.binding(output) != digest:
            raise ValueError("Changed image pool")
        if original._verified(output / key, study.requirements(key), digest):
            print(f"{key} · verified existing fit")
            return
        original.load_plan(prior, prior_sha)
        if not (prior / "full").exists():
            raise RuntimeError("The P123 full fit is still missing. Finish P123 and rerun the batch to avoid duplicate training")
        folder = output / "pool"
        if not original._verified(folder, pool.REQUIRED, expected):
            raise ValueError("Incomplete P125 pool")
        control = image_controls.load_control(prior, output, arch)
        if control is None:
            print(f"{arch} · P123 differs from the requested control, keeping independent training", flush=True)
            return
        weights, source = control
        print(f"{arch} · REUSE {source['checkpoint']} · {source['checkpoint_sha256']}", flush=True)
        worker.update(reused_control=source, worker_sha256=code)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with TemporaryDirectory(dir=output) as directory:
            stage = Path(directory)
            reuse(arch, weights, source, plan, pool.mmap(folder), *pool.load_labels(folder), stage, device,
                  output / f".resume-{digest}-{key}")
            original.load_plan(prior, prior_sha)
            if (study.load(output, expected) != plan or study.binding(output) != digest or implementation() != code
                    or study.environment() != plan["environment"]):
                raise ValueError("Changed study during fit")
            if device == "cuda":
                worker["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            original._publish(stage, output / key, study.requirements(key), digest, worker)


def main():
    os.umask(0o077)
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["worker"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arch", required=True, choices=sorted(REUSABLE))
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--binding", required=True)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--prior-sha256", required=True)
    parser.add_argument("--worker-sha256", required=True)
    args = parser.parse_args()
    before_fit(args.output, args.arch, args.plan_sha256, args.binding, args.prior, args.prior_sha256, args.worker_sha256)
    study.execute(args.output, args.arch, args.plan_sha256, args.binding)


if __name__ == "__main__":
    main()
