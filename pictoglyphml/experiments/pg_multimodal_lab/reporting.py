import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def completed(path):
    for file in sorted(Path(path).glob("pgx-*/status.json")):
        r = json.loads(file.read_text(encoding="utf-8"))
        if r["status"] == "COMPLETE":
            yield r


def aggregate(path):
    grouped = defaultdict(list)
    for row in completed(path):
        job = {k: v for k, v in row["job"].items() if k not in ("id", "seed")}
        for task, metrics in row["results"]["metrics"].items():
            grouped[(json.dumps(job, sort_keys=True), row.get("cohort_sha256"), task)].append(metrics)
    for (job, sha, task), metrics in grouped.items():
        result = {**json.loads(job), "cohort_sha256": sha, "task": task, "seeds_completed": len(metrics)}
        for key in ("rr", "top1", "top5", "top10", "macro_top1", "support", "ece_10"):
            x = [m[key] for m in metrics if key in m]
            if x:
                result[key + "_mean"] = float(np.mean(x))
                result[key + "_sd"] = float(np.std(x, ddof=1)) if len(x) > 1 else None
        yield result


def paired_controls(path):
    grouped = defaultdict(dict)
    for row in completed(path):
        job = row["job"]
        if job.get("control") not in ("real", "shuffle", "missing", "source"):
            continue
        key = json.dumps({k: v for k, v in job.items() if k not in ("id", "control")}, sort_keys=True)
        for task, metrics in row["results"]["metrics"].items():
            grouped[(key, row.get("cohort_sha256"), task)][job["control"]] = metrics
    for (job, sha, task), arms in grouped.items():
        if "real" not in arms:
            continue
        for control in ("shuffle", "missing", "source"):
            if control in arms:
                yield {**json.loads(job), "task": task, "cohort_sha256": sha, "control": control, **{key + "_delta_real_minus_control": arms["real"][key] - arms[control][key] for key in ("rr", "top1", "top5", "support")}}
