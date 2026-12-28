"""P99–P106. Build a cumulative graph or compare models on the same panels."""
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
    graph = actions.add_parser("graph")
    graph.add_argument("--root", type=Path, default=os.getenv("PICTOGLYPH_RESEARCH_ROOT","/srv/research/PictoGlyph/research"))
    graph.add_argument("--output", required=True, type=Path)
    graph.add_argument("--unicode",action="store_true")
    for option in ("sqlite", "maya", "atlas", "languages"):
        graph.add_argument("--"+option, type=Path)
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
            p.add_argument("--previous", type=Path)
            p.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.output.is_symlink():
        parser.error("Use a real output directory")
    output = args.output.resolve()
    study.check_mount(output)
    if args.action == "graph":
        from .registry import build
        build(args.root.resolve(), output, snapshot=args.sqlite, maya=args.maya, atlas=args.atlas, unicode=args.unicode, languages=args.languages)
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
    plan = study.prepare(root, output, previous=args.previous, resume=args.resume, public_only=args.action == "public-check")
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
