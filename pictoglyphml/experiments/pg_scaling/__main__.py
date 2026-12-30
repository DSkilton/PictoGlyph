"""Run P148–P150 and refresh P151 from the verified research folders."""
import argparse
import os
from pathlib import Path
import tempfile

from ..pg_expert_memory import ledger
from ..pg_expert_memory.__main__ import browse
from . import study


def remember(output, only_job=None):
    plan = study.load(output)
    old = study.previous.location(Path(plan["root"]), plan["scope"])
    with study.lock(output / ".memory.lock"):
        with ledger.connect(output / "evidence.sqlite3", write=True) as db:
            count = ledger.verified(db, output, only_job)
            if plan["anchor"]:
                study.previous.load(old, plan["anchor"])
                count += ledger.verified(db, old, only_job)
            with tempfile.TemporaryDirectory(dir=output) as tmp:
                page = Path(tmp) / "memory.html"
                if db.execute("SELECT 1 FROM evidence LIMIT 1").fetchone():
                    n = browse(db, page)
                    page.replace(output / "memory.html")
                    print(f"{n:,} comparisons · {count:,} new · {output / 'memory.html'}")
                else:
                    print("No completed comparisons yet")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("run", "results", "memory"):
        actions.add_parser(name)
    actions.add_parser("status").add_argument("--verify", action="store_true")
    actions.add_parser("pilot").add_argument("--fetch", action="store_true")
    worker = actions.add_parser("worker")
    worker.add_argument("--job", choices=study.JOBS, required=True)
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--digest", required=True)
    args = parser.parse_args()
    if args.action == "worker":
        study.execute(args.output, args.job, args.digest)
        remember(args.output, args.job)
        return
    scope = "pilot" if args.action == "pilot" else os.environ.get("PG_EXPERT_SCOPE", "core")
    root = Path(os.environ.get("PICTOGLYPH_RESEARCH_ROOT", "/srv/research/PictoGlyph/research")).absolute()
    path = Path(os.environ.get("GPUQ", "/mnt/e/ml/projects/gpu-queue")).absolute()
    output = study.location(root, scope)
    if args.action == "results":
        print(output)
    elif args.action == "memory":
        remember(output)
    elif args.action == "status":
        plan = study.load(output)
        study.refresh(output, args.verify)
        if scope != "pilot":
            queue = study.gpuq.connect(path)
            if str(queue.home) != plan["queue"]:
                parser.error("Use the original queue")
            study.gpuq.status(queue, output)
        if args.verify:
            remember(output)
    elif args.action == "pilot":
        study.prepare(root, "pilot", "cpu", args.fetch)
        digest = study.sha(output / "plan.json")
        for job in study.JOBS:
            study.execute(output, job, digest)
        remember(output)
    else:
        if scope == "pilot":
            parser.error("Use pilot for the CPU study")
        queue = study.gpuq.connect(path)
        study.gpuq.online(queue, path, root)
        models = os.environ.get("PICTOGLYPH_MODEL_ROOT")
        study.prepare(root, scope, queue.home, model_root=Path(models) if models else None)
        study.enqueue(queue, output)


if __name__ == "__main__":
    main()
