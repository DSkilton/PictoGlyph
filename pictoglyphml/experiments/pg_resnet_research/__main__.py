"""Run, inspect or use the private reader study."""
import argparse
import json
import os
from pathlib import Path

from ..pg_image_library import additional
from . import panels, sequence, study, vision


def tile(path):
    if not 0 < path.stat().st_size <= 8 * 1024**2:
        raise ValueError("Supply a single glyph crop up to 8 MiB")
    pixels = additional._tile(additional._grey(path.read_bytes()))
    if pixels is None:
        raise ValueError("No visible ink in the crop")
    return pixels[None]


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("run")
    commands.add_parser("status").add_argument("--verify", action="store_true")
    commands.add_parser("results")
    worker = commands.add_parser("worker")
    worker.add_argument("--output", type=Path, required=True)
    for flag in ("--job", "--plan-sha256", "--binding"):
        worker.add_argument(flag, required=True)
    image = commands.add_parser("predict")
    image.add_argument("--image", type=Path, required=True)
    image.add_argument("--previous", type=Path)
    image.add_argument("--job", default="full-library-s119")
    gap = commands.add_parser("complete")
    gap.add_argument("--corpus", required=True)
    gap.add_argument("--arm", choices=("selected", "full"), default="full")
    gap.add_argument("--left", nargs="+", required=True)
    gap.add_argument("--right", nargs="+", required=True)
    for name in ("site", "period", "object_type", "motif"):
        gap.add_argument("--" + name.replace("_", "-"))
    args = parser.parse_args()
    if args.action == "worker":
        return study.execute(args.output, args.job, args.plan_sha256, args.binding)
    root = Path(os.environ["PICTOGLYPH_RESEARCH_ROOT"])
    scope = Path(os.environ["SCOPE132"]).absolute() if os.getenv("SCOPE132") else None
    if args.action == "run":
        return study.run(root, Path(os.environ["GPUQ"]), scope)
    output, _, _, _ = study.locations(root, scope)
    if args.action == "results":
        print(output)
        return
    if not (output / "pool/receipt.sha256").is_file():
        parser.error(f"P132 preparation incomplete in {output}. Check the launcher log or run the launcher first.")
    plan = study.load(output)
    if args.action == "status":
        study.refresh(output, plan, study.binding(output, deep=args.verify), deep=args.verify)
        study.gpuq.status(study.gpuq.connect(Path(os.environ["GPUQ"])), output)
        return
    name = args.job if args.action == "predict" else "P138"
    if name not in plan["jobs"] or (name == "P138") != (args.action == "complete"):
        parser.error("Choose a planned visual job for predict, or use complete for P138")
    if study.result(output, name, study.binding(output), deep=True) is None:
        parser.error(f"Wait for {name} to finish")
    if args.action == "predict":
        prior = tile(args.previous) if args.previous else None
        answer = vision.predict(output / name, tile(args.image), previous=prior)[0]
    else:
        previous = Path(plan["previous"])
        panels.pinned(previous / "sequence", plan["receipts"]["sequence"], "model.pt")
        meta = {k: getattr(args, k) for k in ("site", "period", "object_type", "motif") if getattr(args, k)}
        answer = sequence.predict(output / name, previous, args.corpus, args.left, args.right, arm=args.arm, metadata=meta)
    print(json.dumps(answer, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
