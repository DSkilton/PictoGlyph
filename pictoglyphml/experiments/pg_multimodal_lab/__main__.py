from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from .data import Cohort, digest, load_manifest, verify, write_json, write_rows
from .experiments import dispatch
from .graph_viewer import add_candidates, cohort_graph, render, sqlite_graph
from .plan import build


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fingerprint(config):
    code = {p.name: digest(p) for p in sorted(Path(__file__).parent.iterdir()) if p.is_file() and p.suffix in {".py", ".html"}}
    versions = {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__}
    if config.get("deep"):
        try:
            import torch
            versions["torch"] = str(torch.__version__)
        except ImportError:
            versions["torch"] = "unavailable"
    return hashlib.sha256(json.dumps({"config": config, "code": code, "versions": versions}, sort_keys=True).encode()).hexdigest(), code, versions


def validate_config(config):
    if config.get("device", "cpu") not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    for key in ("max_train", "max_validation", "cpu_threads", "max_pairs", "permutations", "epochs", "batch_size", "joint_dimension"):
        if key in config and (not isinstance(config[key], int) or config[key] < 1):
            raise ValueError(f"Invalid positive integer: {key}")
    if "seeds" in config and (not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]) or any(not isinstance(s, int) for s in config["seeds"])):
        raise ValueError("seeds must be a nonempty list of distinct integers")
    if not config.get("manifest") or not config.get("manifest_sha256"):
        raise ValueError("A manifest and recorded SHA-256 are required")
    if set(config.get("views", {})) & set(config.get("text_views", {})):
        raise ValueError("Image and text view names must be distinct")
    for name, spec in {**config.get("views", {}), **config.get("text_views", {})}.items():
        if name.startswith("ink"):
            raise ValueError("ink-prefixed names are reserved for raw image arms")
        for key in ("path", "sha256", "profile"):
            if not spec.get(key):
                raise ValueError(f"View {name} must declare {key}")
        if spec.get("uses_target_labels") is not False:
            raise ValueError(f"View {name} must explicitly certify no target-label-derived feature inputs")
    for name in config.get("partial_target_views", []):
        if name not in config.get("views", {}) or config["views"][name].get("partial_target") is not True:
            raise ValueError("Observed-target fusion requires an explicitly partial-target cache")
    return config


def out_path(path, config, resume=False):
    output = Path(path).resolve()
    if output.is_relative_to(Path(config["manifest"]).resolve().parent):
        raise ValueError("Output must be outside release directory")
    output.mkdir(parents=True, exist_ok=resume)
    return output


@contextlib.contextmanager
def lock(config, output):
    with (output / ".queue.lock").open("a+") as queue:
        fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if config.get("device", "cpu") == "cuda" and config.get("deep"):
            if not config.get("gpu_lock"):
                raise ValueError("Point gpu_lock to the EXISTING lock used by the GPU runner")
            path = Path(config["gpu_lock"])
            if not path.is_file():
                raise ValueError("Shared GPU lock does not exist")
            with path.open("r+b") as gpu:
                fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
                yield
        else:
            yield


def eligibility(cohort, job):
    if job["family"] in ("visual", "cluster") and job["subset"] == "all":
        if job["family"] == "visual" and len({r["label"] for r in cohort.train if r["label"]}) < 2:
            return "Fewer than two labelled training classes"
    if job["family"] == "relationship":
        if sum(bool(r.get(job["field"])) for r in cohort.val) < 3:
            return f"Insufficient held-out {job['field']} evidence"
    if job["family"] in ("graph", "transfer"):
        if not any(r.get("parallel_id") for r in cohort.val) or not any(r.get("parallel_id") for r in cohort.train):
            return "Independent parallel assertions unavailable"
        if job["family"] == "graph" and job["weight"] > 0:
            links = defaultdict(set)
            for r in cohort.train:
                if r.get("parallel_id"):
                    links[r["parallel_id"]].add(r["group"])
            if not any(len(groups) > 1 for groups in links.values()):
                return "No independent training artefact parallel edges"
        if job["family"] == "transfer" and len({r["script"] for r in cohort.train + cohort.val}) < 2:
            return "No cross-script reference candidates"
    return None


def report(output):
    rows, failed = [], []
    for status in sorted(Path(output).glob("pgx-*/status.json")):
        result = read_json(status)
        job = result["job"]
        if result["status"] != "COMPLETE":
            failed.append({"id": job["id"], "family": job["family"], "status": result["status"], "reason": result.get("reason", "")})
            continue
        for task, values in result["results"]["metrics"].items():
            rows.append({**job, "task": task, **values, "cohort_sha256": result.get("cohort_sha256"), "elapsed_seconds": result["elapsed_seconds"]})
        if result["results"]["diagnostics"]:
            rows.append({**job, "task": "diagnostics", **result["results"]["diagnostics"], "cohort_sha256": result.get("cohort_sha256"), "elapsed_seconds": result["elapsed_seconds"]})
    return rows, failed


def run(args, config):
    verify(config["manifest"], config["manifest_sha256"])
    for view in {**config.get("views", {}), **config.get("text_views", {})}.values():
        verify(view["path"], view["sha256"])
        if Path(view["path"]).suffix == ".npy":
            verify(view["index"], view["index_sha256"])
    output = out_path(args.output, config, args.resume)
    ident, code, versions = fingerprint(config)
    with lock(config, output), threadpool_limits(limits=config.get("cpu_threads", 4)):
        plan_path = output / "plan.json"
        plan = {"fingerprint": ident, "config": config, "code_sha256": code, "versions": versions, "jobs": build(config)}
        if plan_path.exists():
            if not args.resume or read_json(plan_path) != plan:
                raise ValueError("Plan/config/code changed; use a fresh output root")
        else:
            if any(output.glob("pgx-*")):
                raise ValueError("Existing job directories without plan")
            write_json(plan_path, plan)
        cache = {}
        attempted = 0
        for job in plan["jobs"]:
            if args.family and job["family"] not in args.family:
                continue
            if args.job and job["id"] not in args.job:
                continue
            target = output / job["id"]
            if target.exists():
                continue
            if args.limit is not None and attempted >= args.limit:
                break
            target.mkdir()
            attempted += 1
            started = time.monotonic()
            status = {"job": job, "status": "RUNNING", "reserved_test_evaluated": False}
            write_json(target / "status.json", status)
            try:
                key = (job["split"], job["subset"])
                if key not in cache:
                    try:
                        cache[key] = Cohort.create(config, *key)
                    except ValueError as error:
                        if str(error).startswith("No eligible rows") or str(error).startswith("No complete artefact groups"):
                            cache[key] = str(error)
                        else:
                            raise
                cohort = cache[key]
                reason = cohort if isinstance(cohort, str) else eligibility(cohort, job)
                if reason:
                    status.update(status="BLOCKED_DATA", reason=reason)
                else:
                    write_rows(target / "cohort.csv", [{"id": r["id"], "sha256": r["sha256"], "group": r["group"], "original_partition": r["partition"], "study_partition": split} for split, rows in (("train", cohort.train), ("validation", cohort.val)) for r in rows])
                    status.update(status="COMPLETE", results=dispatch(config, cohort, job, target), cohort_sha256=digest(target / "cohort.csv"))
            except (ValueError, RuntimeError, ImportError, OSError) as error:
                status.update(status="FAILED", reason=str(error))
                (target / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            finally:
                status["elapsed_seconds"] = time.monotonic() - started
                write_json(target / "status.json", status)
            print(f"{job['id']} {job['family']}: {status['status']}", flush=True)
            if status["status"] == "FAILED" and args.stop_on_failure:
                break
    rows, failures = report(output)
    print(f"{len(rows)} result rows; {len(failures)} blocked, failed or interrupted jobs; report separately.")


def main():
    parser = argparse.ArgumentParser(description="PictoGlyph post-submission research. No database writes or reserved-test evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "plan", "run", "graph"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        if name != "audit":
            p.add_argument("--output", required=True)
        if name == "run":
            p.add_argument("--resume", action="store_true")
            p.add_argument("--limit", type=int)
            p.add_argument("--family", action="append")
            p.add_argument("--job", action="append")
            p.add_argument("--stop-on-failure", action="store_true")
        if name == "graph":
            p.add_argument("--limit", type=int, default=300)
            p.add_argument("--candidates")
            p.add_argument("--candidates-sha256")
    p = sub.add_parser("report")
    p.add_argument("--runs", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("adapt")
    p.add_argument("--manifest", required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--context", required=True)
    p.add_argument("--context-sha256", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("sqlite-graph")
    p.add_argument("--database", required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--schema")
    p.add_argument("--focus")
    p.add_argument("--search")
    p.add_argument("--relation")
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=300)
    args = parser.parse_args()
    if args.command == "adapt":
        from .adapter import adapt
        print(adapt(args.manifest, args.manifest_sha256, args.context, args.context_sha256, args.output))
        return
    if args.command == "report":
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=False)
        rows, failures = report(args.runs)
        write_rows(output / "results.csv", rows)
        write_rows(output / "incomplete.csv", failures)
        from .reporting import aggregate, paired_controls
        write_rows(output / "seed_summary.csv", aggregate(args.runs))
        write_rows(output / "control_deltas.csv", paired_controls(args.runs))
        plan = read_json(Path(args.runs) / "plan.json")
        completed = {p.parent.name for p in Path(args.runs).glob("pgx-*/status.json")}
        write_rows(output / "not_started.csv", [j for j in plan["jobs"] if j["id"] not in completed])
        return
    if args.command == "sqlite-graph":
        if not 1 <= args.limit <= 2000:
            parser.error("limit must be 1–2000")
        from .graph_viewer import PICTOGLYPH_SCHEMA
        render(sqlite_graph(args.database, args.sha256, read_json(args.schema) if args.schema else PICTOGLYPH_SCHEMA, args.limit, args.focus, args.search, args.relation), args.output)
        return
    config = validate_config(read_json(args.config))
    if args.command == "audit":
        rows, reserved = load_manifest(config["manifest"], config["manifest_sha256"])
        print(json.dumps({"development": len(rows), "reserved_excluded": len(reserved), "scripts": sorted({r["script"] for r in rows}), "sources": sorted({r["source"] for r in rows}), "coverage": {k: sum(bool(r.get(k)) for r in rows) for k in ("label", "text", "text_evidence", "sequence_id", "sequence_evidence", "parallel_id", "date_min", "region", "material", "style", "duplicate_cluster")}}, indent=2))
    elif args.command == "plan":
        out = out_path(args.output, config)
        jobs = build(config)
        write_json(out / "plan.json", {"config": config, "jobs": jobs})
        print(f"{len(jobs)} planned jobs; none executed")
    elif args.command == "run":
        run(args, config)
    elif args.command == "graph":
        if not 1 <= args.limit <= 2000:
            parser.error("limit must be 1–2000")
        graph = cohort_graph(Cohort.create(config), args.limit)
        if args.candidates:
            if not args.candidates_sha256:
                parser.error("--candidates-sha256 is required")
            add_candidates(graph, args.candidates, args.candidates_sha256)
        output = Path(args.output).resolve()
        if output.is_relative_to(Path(config["manifest"]).resolve().parent):
            raise ValueError("Viewer output must be outside release directory")
        render(graph, output)


if __name__ == "__main__":
    main()
