import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

from threadpoolctl import threadpool_limits

from ..__main__ import fingerprint, lock, validate_config
from ..data import digest, verify, write_json, write_rows
from .datasets import fetch, stage, approve
from .research import BlockedData, audit, execute, make_plan


def get_config(path):
    return validate_config(json.loads(Path(path).read_text()))


def make_jobs(config, args):
    available = sorted(config.get("views", {})) + (["ink16", "ink32"] if config.get("image_root") else [])
    views = list(dict.fromkeys(args.view or available))
    if set(views) - set(available):
        raise ValueError("Unknown image view")
    return make_plan(config, args.priority or [4, 5, 6, 7, 8], views)


def summarise(root):
    plan = json.loads((root / "plan.json").read_text())
    rows, status_rows = [], []
    for job in plan["jobs"]:
        path = root / job["id"] / "status.json"
        data = json.loads(path.read_text()) if path.exists() else {"status": "NOT_STARTED"}
        status_rows.append({**job, "status": data["status"], "reason": data.get("reason", ""), "seconds": data.get("elapsed_seconds", "")})
        for task, metrics in data.get("results", {}).get("metrics", {}).items():
            rows.append({**job, "task": task, **metrics})
        diagnostics = data.get("results", {}).get("diagnostics", {})
        if diagnostics:
            rows.append({**job, "task": "diagnostics", **diagnostics})
    return rows, status_rows


def run(config, args):
    jobs = make_jobs(config, args)
    root = Path(args.output).resolve()
    if root.is_relative_to(Path(config["manifest"]).resolve().parent):
        raise ValueError("Output must be outside the release directory")
    signature, parent_code, versions = fingerprint(config)
    code = {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}
    identity = hashlib.sha256(json.dumps({"base": signature, "phase2": code, "jobs": jobs}, sort_keys=True).encode()).hexdigest()
    plan = {"fingerprint": identity, "jobs": jobs, "config": config, "code": {**parent_code, **{"phase2/" + k: v for k, v in code.items()}}, "versions": versions, "reserved_test_evaluated": False}
    root.mkdir(parents=True, exist_ok=args.resume)
    with lock(config, root), threadpool_limits(limits=config.get("cpu_threads", 6)):
        plan_path = root / "plan.json"
        if plan_path.exists():
            if not args.resume or json.loads(plan_path.read_text())["fingerprint"] != identity:
                raise ValueError("Resume fingerprint changed; use a new output root")
        else:
            write_json(plan_path, plan)
        for spec in [*config.get("views", {}).values(), *config.get("text_views", {}).values()]:
            verify(spec["path"], spec["sha256"])
            if Path(spec["path"]).suffix == ".npy":
                verify(spec["index"], spec["index_sha256"])
        print(f"{len(jobs)} planned P4–P8 jobs", flush=True)
        count = 0
        for job in jobs:
            destination = root / job["id"]
            if destination.exists():
                continue
            if args.only_job and job["id"] not in args.only_job:
                continue
            if args.limit is not None and count >= args.limit:
                break
            destination.mkdir()
            count += 1
            started = time.monotonic()
            result = {"job": job, "status": "RUNNING", "reserved_test_evaluated": False}
            write_json(destination / "status.json", result)
            try:
                result.update(status="COMPLETE", results=execute(config, job, destination))
                result["cohort_sha256"] = digest(destination / "cohort.csv")
            except BlockedData as error:
                result.update(status="BLOCKED_DATA", reason=str(error))
            except Exception as error:
                result.update(status="FAILED", reason=f"{type(error).__name__}: {error}")
            result["elapsed_seconds"] = time.monotonic() - started
            write_json(destination / "status.json", result)
            print(f"{job['id']} P{job['priority']} {job['family']}: {result['status']} {result.get('reason', '')}", flush=True)
            if args.stop_on_failure and result["status"] == "FAILED":
                break
        _, statuses = summarise(root)
        counts = dict(Counter(f"P{r['priority']}:{r['status']}" for r in statuses))
        write_json(root / "progress.json", counts)
        print(json.dumps(counts, indent=2), flush=True)


def report(args):
    root = Path(args.runs).resolve()
    output = Path(args.output).resolve()
    rows, statuses = summarise(root)
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "results.csv", rows)
    write_rows(output / "statuses.csv", statuses)
    write_json(output / "summary.json", {"counts": dict(Counter(f"P{r['priority']}:{r['status']}" for r in statuses)), "reserved_test_evaluated": False, "note": "Development only. Deterministic arms and repeated seeds are not independent datasets."})


def cli():
    parser = argparse.ArgumentParser(description="PictoGlyph P4–P8 evidence-aware research")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--dataset", choices=("catmus", "honkoku"), required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--max-shards", type=int, default=24)
    p.add_argument("--max-gib", type=float, default=3.)
    p.add_argument("--max-shard-mib", type=float, help="Optional upper bound for an individual shard")
    p.add_argument("--attempts", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("stage")
    p.add_argument("--download", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--per-group", type=int, default=120)
    p.add_argument("--max-rows", type=int, default=8000)
    p.add_argument("--seed", type=int, default=2026)
    p = sub.add_parser("approve")
    p.add_argument("--staged", required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--protected", nargs=2, action="append", metavar=("MANIFEST", "SHA256"), required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument("--review-reference", required=True)
    p.add_argument("--output", required=True)
    for name in ("audit", "plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        if name in ("plan", "run"):
            p.add_argument("--priority", type=int, choices=range(4, 9), action="append")
            p.add_argument("--view", action="append")
        if name == "run":
            p.add_argument("--output", required=True)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--limit", type=int)
            p.add_argument("--only-job", action="append")
            p.add_argument("--stop-on-failure", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--runs", required=True)
    p.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "fetch":
        if args.max_shards < 1 or not 0 < args.max_gib <= 100:
            parser.error("Invalid acquisition budget")
        fetch(args.dataset, args.output, args.revision, args.max_shards, args.max_gib, resume=args.resume, max_shard_mib=args.max_shard_mib, attempts=args.attempts)
    elif args.command == "stage":
        if args.per_group < 1 or args.max_rows < 4:
            parser.error("Invalid cohort bounds")
        stage(args.download, args.output, args.per_group, args.max_rows, args.seed)
    elif args.command == "approve":
        approve(args.staged, args.manifest_sha256, args.protected, args.reviewer, args.review_reference, args.output)
    elif args.command == "audit":
        print(json.dumps(audit(get_config(args.config)), indent=2))
    elif args.command == "plan":
        print(json.dumps(make_jobs(get_config(args.config), args), indent=2))
    elif args.command == "run":
        run(get_config(args.config), args)
    elif args.command == "report":
        report(args)


if __name__ == "__main__":
    cli()
