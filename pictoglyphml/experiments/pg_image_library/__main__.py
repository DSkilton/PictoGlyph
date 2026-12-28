"""PictoGlyph Image Lab · local development images and model comparisons."""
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
    for action in ("audit", "submit", "worker", "status", "public-check", "predict", "complete"):
        p = actions.add_parser(action)
        p.add_argument("--output", required=True, type=Path)
        if action in {"submit", "status"}:
            p.add_argument("--queue", type=Path, default=os.getenv("GPUQ", "/mnt/e/ml/projects/gpu-queue"))
        if action in {"audit", "submit", "public-check"}:
            p.add_argument("--research-root", type=Path, default=os.getenv("PICTOGLYPH_RESEARCH_ROOT", "/srv/research/PictoGlyph/research"))
        if action in {"audit", "submit"}:
            p.add_argument("--library", type=Path, required=action == "audit")
        if action == "audit":
            p.add_argument("--skip-recovery", action="store_true")
        if action in {"submit", "public-check"}:
            p.add_argument("--archive", type=Path)
            p.add_argument("--graph", type=Path)
            p.add_argument("--resnet18", action="store_true", default=None)
            p.add_argument("--sequences", action="store_true", default=None)
            p.add_argument("--panel", choices=["all", "four"])
            p.add_argument("--epochs", type=int)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--offline", action="store_true")
        if action == "submit":
            p.add_argument("--sources", nargs="*", choices=["auto", "devanagari", "hiragana", "litterarum"],
                           help="Default auto uses every verified source. Supply names to require them, or none for Omniglot alone")
        if action == "worker":
            p.add_argument("--plan-sha256", required=True)
        if action == "complete":
            p.add_argument("--corpus", required=True)
            p.add_argument("--left", nargs="+", required=True)
            p.add_argument("--right", nargs="+", default=[])
            p.add_argument("--arm", choices=study.ARMS, default="full")
        if action == "predict":
            p.add_argument("--method", choices=["chosen","residual","resnet18","scratch","shared","soft","adaptive","hard","retrieval"], default="chosen")
            p.add_argument("--image", required=True, type=Path)
            p.add_argument("--script", help="Use the specialist for a known alphabet ID")
            p.add_argument("--arm", choices=study.ARMS, default="full")
    args = parser.parse_args()
    if args.output.is_symlink():
        parser.error("Use a real run directory")
    output = args.output.resolve()
    study.check_mount(output)
    if args.action == "worker":
        return study.execute(output, args.plan_sha256, "cuda")
    if args.action in {"status", "predict", "complete"}:
        if not (output / "plan.sha256").is_file():
            parser.error("No plan here. Use the original study directory")
        plan = study.load_plan(output)
        if args.action == "status":
            queue = study.gpuq.connect(args.queue.resolve()) if plan["device"] == "cuda" else None
            return study.status(output, queue)
        if not study.completed(output):
            parser.error("Wait for the completed model")
        if args.action == "complete":
            if not plan["sequence"]:
                parser.error("Choose a study with --sequences")
            from .sequence import predict as complete
            result = complete(output / "sequence/model.pt", args.corpus, args.left, args.right, args.arm)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if args.method == "resnet18" and not plan["resnet18"]:
            parser.error("Choose a study with --resnet18")
        if args.script and args.method != "chosen":
            parser.error("--script selects the known-alphabet specialist, omit --method")
        from .report import predict
        print(json.dumps(predict(output / args.arm, args.image, args.script, args.method), ensure_ascii=False, indent=2, allow_nan=False))
        return
    root = args.research_root.resolve()
    study.check_mount(root)
    if args.action == "audit":
        return study.audit(root, output, args.library.absolute(), not args.skip_recovery)
    options = dict(sequences=args.sequences, resnet18=args.resnet18, panel=args.panel, epochs=args.epochs, resume=args.resume, offline=args.offline,
                   archive=args.archive.absolute() if args.archive else None, graph=args.graph.absolute() if args.graph else None)
    if args.action == "public-check":
        study.prepare(root, output, device="cpu", **options)
        return study.execute(output, study.sha(output / "plan.json"), "cpu")
    import torch
    if not torch.version.cuda:
        parser.error("Activate the CUDA-enabled pictoglyph environment")
    queue = study.gpuq.connect(args.queue.resolve())
    study.gpuq.check_lock(queue, root)
    plan = study.prepare(root, output, library=args.library.absolute() if args.library else None, requested=args.sources, **options)
    study.gpuq.online(queue, args.queue.resolve(), root)
    study.enqueue(queue, output, plan, args.resume)


if __name__ == "__main__":
    main()
