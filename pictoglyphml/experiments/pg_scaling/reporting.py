"""Matched changes for doubling head count or width, resampling whole validation parents."""
from collections import defaultdict
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from ..pg_experts import report
from ..pg_extended_research.common import csv_write, json_write
from .fitting import GRID


def step_pairs(names):
    for name, config in GRID.items():
        if name not in names:
            continue
        w, h = config["width"], config["heads"]
        for axis, prior in (("heads", f"mha{w}h{h//2}"), ("width", f"mha{w//2}h{h}"),
                            ("both", f"mha{w//2}h{h//2}")):
            if prior in names:
                yield axis, prior, name


def paired(results):
    by_arm = defaultdict(list)
    for job, item in sorted(results.items()):
        by_arm[item["arm"]].append(item)
    for arm, group in by_arm.items():
        for corpus, panel in group[0]["cohorts"].items():
            parents = np.asarray(panel["parent_counts"])
            rows = [{r["method"]: r["credit_by_parent"] for r in g["rows"][corpus]} for g in group]
            pairs = list(step_pairs(rows[0]))
            if not pairs:
                continue
            changes = np.array([[np.subtract(row[end], row[start]) for _, start, end in pairs] for row in rows])
            mean = changes.mean(axis=0)
            by_seed = changes.sum(axis=2) * 100 / parents.sum()
            rng = np.random.default_rng(150)
            draws = []
            for _ in range(report.DRAWS // 50):
                sample = rng.multinomial(len(parents), np.full(len(parents), 1 / len(parents)), size=50)
                draws.append(100 * (sample @ mean.T) / (sample @ parents)[:, None])
            lo, hi = np.quantile(np.vstack(draws), [.025, .975], axis=0)
            for i, (axis, start, end) in enumerate(pairs):
                yield dict(arm=arm, corpus=corpus, axis=axis, start=start, end=end, n=int(parents.sum()),
                           parents=len(parents), seeds=len(group), gain_pp=float(by_seed[:, i].mean()),
                           low_pp=float(lo[i]), high_pp=float(hi[i]), min_seed_pp=float(by_seed[:, i].min()),
                           max_seed_pp=float(by_seed[:, i].max()))


def tables(results):
    summary, seeds, _, models = report.combine(results)
    sizes = defaultdict(list)
    for model in models:
        job, name = model["job"], model["method"]
        record = results[job]["final"][name]
        w, h = GRID[name]["width"], GRID[name]["heads"]
        model.update(width=w, heads=h, head_dim=w // h, seconds=record.get("seconds"),
                     peak_bytes=record.get("peak_bytes"), reused_p141=Path(model["directory"]).is_absolute())
        sizes[results[job]["arm"], name].append(model)
    for row in summary:
        spec = sizes[row["arm"], row["method"]]
        if spec and len({m["parameters"] for m in spec}) != 1:
            raise ValueError("Parameter count changed between seeds")
        for key in ("width", "heads", "head_dim", "parameters"):
            row[key] = spec[0][key] if spec else None
        seconds = [m["seconds"] for m in spec if m["seconds"] is not None]
        peaks = [m["peak_bytes"] for m in spec if m["peak_bytes"] is not None]
        row.update(seconds=float(np.median(seconds)) if seconds else None, peak_bytes=max(peaks, default=None))
    return {"summary": summary, "seeds": seeds, "models": models, "doublings": list(paired(results))}


def render(output, plan, results, missing):
    data = tables(results)
    for model in data["models"]:
        model["directory"] = str(Path(plan["cache"]) / model["directory"])
    todo = [job for job in plan["jobs"] if job not in results]
    status = "IN_PROGRESS" if todo else "AWAITING_P141" if missing else "COMPLETED_DEVELOPMENT"
    progress = dict(status=status, planned=len(plan["jobs"]), completed=len(results), pending=todo,
                    pending_anchor=missing, scope=plan["scope"], reserved_test_evaluated=False)
    public = dict(summary=data["summary"], steps=data["doublings"], progress=progress)
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    page = template.replace("{{DATA}}", json.dumps(public, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"))
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        for key, table in data.items():
            if table:
                csv_write(stage / f"{key}.csv", table, list(table[0]))
        (stage / "index.html").write_text(page, encoding="utf-8")
        for file in stage.iterdir():
            os.replace(file, output / file.name)
        for key, table in data.items():
            if not table:
                (output / f"{key}.csv").unlink(missing_ok=True)
    json_write(output / "progress.json", progress)
