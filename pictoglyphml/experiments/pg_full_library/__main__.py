"""Compare PictoGlyph image models on one common library."""
import argparse
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

from . import workflow as study


def main():
    os.umask(0o077)
    app = argparse.ArgumentParser(description=__doc__)
    sub = app.add_subparsers(dest="action", required=True)
    for action in ("submit", "public-check", "worker", "status", "inspect", "scope"):
        p = sub.add_parser(action)
        p.add_argument("--output", type=Path, required=True)
        if action in {"submit", "status"}:
            p.add_argument("--queue", type=Path, default=os.getenv("GPUQ", "/mnt/e/ml/projects/gpu-queue"))
        if action in {"submit", "public-check", "scope"}:
            p.add_argument("--research-root", type=Path, default=os.getenv("PICTOGLYPH_RESEARCH_ROOT", "/srv/research/PictoGlyph/research"))
        if action in {"submit", "public-check"}:
            p.add_argument("--archive", type=Path)
            p.add_argument("--offline", action="store_true")
            p.add_argument("--epochs", type=int)
            p.add_argument("--passes", type=int)
            p.add_argument("--resume", action="store_true")
        if action in {"submit", "scope"}:
            p.add_argument("--library", type=Path, required=action == "scope")
        if action == "submit":
            p.add_argument("--local-academic", action="store_true", help="Confirm permission for local research training and scoring of all included sources")
            p.add_argument("--scope", type=Path, help="Private per-source decisions CSV. Pending sources stay on hold by default")
        if action == "worker":
            p.add_argument("--arch", required=True, choices=study.JOBS)
            p.add_argument("--plan-sha256", required=True)
            p.add_argument("--binding", required=True)
        if action == "inspect":
            p.add_argument("--index", type=int, required=True)
    args = app.parse_args()
    output = args.output.absolute()
    if args.action == "worker":
        return study.execute(output, args.arch, args.plan_sha256, args.binding)
    if args.action in {"status", "inspect"}:
        plan = study.load(output)
        queue = study.gpuq.connect(args.queue.resolve()) if args.action == "status" and plan["device"] == "cuda" else None
        ready = study.refresh(output, plan, queue)
        if args.action == "inspect":
            if not ready:
                app.error("No completed comparisons yet")
            study.scores.inspect(output, args.index, [key for arch in ready for key in study.names(arch)])
        return
    root = args.research_root.resolve()
    study.check_mount(root)
    if args.action == "scope":
        study.base._check_paths(root, output, None)
        study.base._library(root, args.library.absolute())
        return study.scope.template(args.library.absolute(), output)
    options = dict(archive=args.archive, offline=args.offline, epochs=args.epochs, passes=args.passes, resume=args.resume)
    if args.action == "public-check":
        study.prepare(root, output, device="cpu", **options)
        for arch in study.JOBS:
            study.execute(output, arch, study.sha(output / "plan.json"), study.binding(output), "cpu")
        return
    queue = study.gpuq.connect(args.queue.resolve())
    study.gpuq.check_lock(queue, root)
    plan = study.prepare(root, output, library=args.library, decisions=args.scope, local_academic=args.local_academic, **options)
    study.gpuq.online(queue, args.queue.resolve(), root)
    study.enqueue(queue, output, plan, args.resume)


if __name__ == "__main__":
    main()
