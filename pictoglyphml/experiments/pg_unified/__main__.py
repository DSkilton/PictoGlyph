"""P115 · Train a shared model and compare it with specialist fits."""
import argparse
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

from . import workflow as study


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    fields = ("site", "period", "object_type", "motif")
    for action in ("submit", "worker", "status", "public-check", "predict"):
        p = actions.add_parser(action)
        p.add_argument("--output", required=True, type=Path)
        if action in {"submit", "status"}:
            p.add_argument("--queue", type=Path, default=os.getenv("GPUQ", "/mnt/e/ml/projects/gpu-queue"))
        if action in {"submit", "public-check"}:
            p.add_argument("--research-root", type=Path, default=os.getenv("PICTOGLYPH_RESEARCH_ROOT", "/srv/research/PictoGlyph/research"))
            p.add_argument("--resume", action="store_true")
        if action == "submit":
            p.add_argument("--previous", type=Path, help="Original P107–P114 directory")
            p.add_argument("--extended", action="store_true", default=None, help="Also require the local LiRE release")
        if action == "worker":
            p.add_argument("--plan-sha256", required=True)
        if action == "predict":
            p.add_argument("--corpus", required=True)
            p.add_argument("--left", nargs="+", required=True)
            p.add_argument("--right", nargs="+", default=[])
            p.add_argument("--mode", choices=("soft", "hard", "shared", "specialist"), default="soft")
            for field in fields:
                p.add_argument("--" + field.replace("_", "-"))
    args = parser.parse_args()
    if args.output.is_symlink():
        parser.error("Use a real run directory")
    output = args.output.resolve()
    study.check_mount(output)
    if args.action == "worker":
        return study.execute(output, args.plan_sha256, "cuda")
    if args.action in {"status", "predict"}:
        if not (output / "plan.sha256").is_file():
            parser.error("No P115 plan found. Use the original output path or launch the study first.")
        plan = study.load_plan(output)
        if args.action == "status":
            queue = study.gpuq.connect(args.queue.resolve()) if plan["device"] == "cuda" else None
            return study.status(output, queue)
        if not study.completed(output):
            parser.error("Wait for the completed model")
        if len(args.left) > 2 or len(args.right) > 2 or any(not t.strip() for t in args.left + args.right):
            parser.error("Supply one or two left tokens and up to two right tokens")
        from .engine import predict
        metadata = {key: getattr(args, key) for key in fields if getattr(args, key) is not None}
        answer = predict(output / "result/model.pt", args.corpus, args.left, args.right, metadata, mode=args.mode)
        print(json.dumps(answer, ensure_ascii=False, indent=2, allow_nan=False))
        return

    root = args.research_root.resolve()
    study.check_mount(root)
    if args.action == "public-check":
        study.prepare(root, output, resume=args.resume, device="cpu")
        return study.execute(output, study.sha(output / "plan.json"), "cpu")
    import torch
    if not torch.version.cuda:
        parser.error("Activate the CUDA-enabled pictoglyph environment")
    queue = study.gpuq.connect(args.queue.resolve())
    study.gpuq.check_lock(queue, root)
    previous = args.previous.absolute() if args.previous else None
    plan = study.prepare(root, output, previous=previous, extended=args.extended, resume=args.resume)
    study.gpuq.online(queue, args.queue.resolve(), root)
    study.enqueue(queue, output, plan, args.resume)


if __name__ == "__main__":
    main()
