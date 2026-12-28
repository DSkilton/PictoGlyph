"""P91–P98. Submit a paired local study, check progress, or verify the public panels on CPU."""
import argparse
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

from . import queueing, study


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    query = actions.add_parser("recall")
    query.add_argument("--output", type=Path, required=True)
    query.add_argument("--arm", choices=study.ARMS, default="full")
    for option in ("left", "right"):
        query.add_argument("--"+option, required=True)
    follow = actions.add_parser("replicate")
    for option in ("output", "panel", "destination"):
        follow.add_argument("--"+option, type=Path, required=True)
    follow.add_argument("--sha256", required=True)
    for action in ("submit", "status", "worker", "public-check"):
        p = actions.add_parser(action)
        p.add_argument("--output", type=Path, required=True)
        if action in {"submit", "status"}:
            p.add_argument("--queue", type=Path, default=os.getenv("GPUQ", "/mnt/e/ml/projects/gpu-queue"))
        if action == "worker":
            p.add_argument("--phase", choices=study.PHASES, required=True)
            p.add_argument("--plan-sha256", required=True)
        if action in {"submit", "public-check"}:
            p.add_argument("--research-root", type=Path, default=os.getenv("PICTOGLYPH_RESEARCH_ROOT", "/srv/research/PictoGlyph/research"))
            p.add_argument("--scope", choices=["pair", "all"], help="P91 and P98 (default) or all eight studies")
            p.add_argument("--resume", action="store_true")
            p.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.output.is_symlink():
        parser.error("Use a real output directory")
    output = args.output.resolve()
    study.check_mount(output)
    if args.action == "recall":
        from .recall import recall
        print(recall(output, args.arm, args.left, args.right))
        return
    if args.action == "replicate":
        from .replication import replicate
        replicate(output, args.panel, args.sha256, args.destination)
        print(args.destination)
        return
    if args.action == "worker":
        study.run_phase(output, args.phase, args.plan_sha256, queueing.cuda_worker())
        return
    if args.action == "status":
        if not (output / "plan.sha256").is_file():
            parser.error(f"No plan in {output}. Check the original run path or launch the study first.")
        plan = study.read_plan(output)
        study.refresh(output, plan)
        if not plan["public_only"]:
            queueing.status(queueing.connect(args.queue.resolve()), output)
        return

    root = args.research_root.resolve()
    study.check_mount(root)
    if args.action == "submit":
        import torch
        if not torch.version.cuda:
            parser.error("Activate the CUDA-enabled pictoglyph environment")
        queue = queueing.connect(args.queue.resolve())
        queueing.check_lock(queue, root)
    plan = study.prepare(root, output, resume=args.resume, offline=args.offline, public_only=args.action == "public-check", scope=args.scope)
    if args.action == "submit":
        queueing.online(queue, args.queue.resolve(), root)
        queueing.enqueue(queue, output, plan, args.resume)
    else:
        print("Local CPU replay on the public sources.")
        digest = study.sha(output / "plan.json")
        for phase in plan["phases"]:
            study.run_phase(output, phase, digest, dict(device="cpu"))


if __name__ == "__main__":
    main()
