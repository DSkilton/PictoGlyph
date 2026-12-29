"""Launch the paired expert study, verify progress or explain a single missing token."""
import argparse
import json
import os
from pathlib import Path

from ..pg_unified import features
from . import experiment, study


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("run")
    commands.add_parser("results")
    commands.add_parser("pilot").add_argument("--fetch", action="store_true")
    commands.add_parser("status").add_argument("--verify", action="store_true")
    worker = commands.add_parser("worker")
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--job", choices=study.JOBS, required=True)
    worker.add_argument("--digest", required=True)
    reader = commands.add_parser("complete")
    reader.add_argument("--job", choices=study.JOBS, default="full-s17")
    reader.add_argument("--corpus", required=True)
    reader.add_argument("--left", required=True, nargs="+")
    reader.add_argument("--right", required=True, nargs="+")
    reader.add_argument("--mode", choices=experiment.ROUTES + tuple("stat-" + k for k in experiment.ROUTES), default="soft")
    for field in features.FIELDS:
        reader.add_argument("--" + field)
    args = parser.parse_args()
    if args.action == "worker":
        return study.execute(args.output, args.job, args.digest)
    root = Path(os.environ.get("PICTOGLYPH_RESEARCH_ROOT", "/srv/research/PictoGlyph/research")).absolute()
    queue_path = Path(os.environ.get("GPUQ", "/mnt/e/ml/projects/gpu-queue")).absolute()
    scope = "pilot" if args.action == "pilot" else os.environ.get("PG_EXPERT_SCOPE", "core")
    output = study.location(root, scope)
    if args.action == "results":
        print(output)
    elif args.action == "run":
        if scope == "pilot":
            parser.error("Use pilot for the three-script CPU run")
        queue = study.gpuq.connect(queue_path)
        study.gpuq.online(queue, queue_path, root)
        study.prepare(root, scope, queue.home)
        study.enqueue(queue, output)
    elif args.action == "pilot":
        output, plan, rows = study.prepare(root, scope, "cpu", fetch=args.fetch)
        expected = study.sha(output / "plan.json")
        for name in study.JOBS:
            study.execute(output, name, expected, (rows, plan["source"]))
    elif args.action == "status":
        study.refresh(output, args.verify)
        if scope != "pilot":
            queue = study.gpuq.connect(queue_path)
            if str(queue.home) != study.load(output)["queue"]:
                parser.error("Use the configured queue for this run")
            study.gpuq.status(queue, output)
    else:
        plan = study.load(output)
        if plan["environment"] != study.environment():
            parser.error("Use the same code and environment as the study")
        metrics = study.result(output, args.job, deep=True)
        if metrics is None:
            parser.error("Wait for the specified reader")
        metadata = {k: getattr(args, k) for k in features.FIELDS if getattr(args, k)}
        answer = experiment.predict(output / args.job, output / "fits", metrics, args.corpus,
                                    args.left, args.right, metadata, args.mode)
        print(json.dumps(answer, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
