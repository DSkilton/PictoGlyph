"""Paired reports. Seeds share validation questions and never inflate the sample size."""
from collections import defaultdict
from html import escape
import os
from pathlib import Path
import tempfile

import numpy as np

from ..pg_extended_research.common import csv_write, json_write

KEYS = ("phase", "method", "n", "parents", "unseen")
METRICS = ("top1", "top3", "equal_parent_top1", "gain_pp", "improved", "declined")
DRAWS = 1000


def combine(results):
    arms, question_ids, values, weights, models = defaultdict(list), {}, [], [], []
    for job, data in sorted(results.items()):
        arm, seed = data["arm"], data["seed"]
        if job != f"{arm}-s{seed}" or data["reserved_test_evaluated"] is not False:
            raise ValueError("Unexpected development result")
        arms[arm].append(data)
        for stage in ("calibration", "final"):
            for name, spec in data[stage].items():
                models.append(dict(job=job, stage=stage, method=name, parameters=spec["parameters"],
                                   directory=spec["path"], sha256=spec["weights"]))
        for corpus, rows in data["rows"].items():
            panel = data["cohorts"][corpus]
            key = (panel["questions"], panel["parent_hash"], panel["parent_counts"])
            if question_ids.setdefault(corpus, key) != key:
                raise ValueError("Cannot pair different questions or parent groups")
            for row in rows:
                values.append(dict(arm=arm, seed=seed, corpus=corpus, **{k: row[k] for k in KEYS + METRICS}))
            for mode, usage in data["usage"][corpus].items():
                weights.extend(dict(arm=arm, seed=seed, corpus=corpus, mode=mode, expert=m, mean_weight=w)
                               for m, w in usage.items())
    summary = []
    for arm, panel in sorted(arms.items()):
        for corpus, (_, _, counts) in question_ids.items():
            members = [p["rows"][corpus] for p in panel]
            methods = [row["method"] for row in members[0]]
            if len(set(methods)) != len(methods) or "counts" not in methods:
                raise ValueError("Expected distinct methods and a two-sided count control")
            credits = []
            for rows in members:
                if [row["method"] for row in rows] != methods or any(r["n"] != sum(counts) for r in rows):
                    raise ValueError("Incomplete method comparison")
                credits.append([r["credit_by_parent"] for r in rows])
            mean = np.mean(credits, axis=0)
            delta = mean - mean[methods.index("counts")]
            rng = np.random.default_rng(147)
            replicates = []
            for _ in range(DRAWS // 50):
                indices = rng.integers(len(counts), size=(50, len(counts)))
                sample = np.stack([np.bincount(i, minlength=len(counts)) for i in indices])
                replicates.append(100 * (sample @ delta.T) / (sample @ counts)[:, None])
            lo, hi = np.quantile(np.vstack(replicates), [.025, .975], axis=0)
            for i, rows in enumerate(zip(*members, strict=True)):
                tags = {k: rows[0][k] for k in KEYS}
                if any(any(r[k] != v for k, v in tags.items()) for r in rows):
                    raise ValueError("Mismatched cohort across seeds")
                means = {k: float(np.mean([r[k] for r in rows])) for k in METRICS}
                sd = float(np.std([r["top1"] for r in rows], ddof=1) * 100) if len(rows) > 1 else None
                summary.append(dict(arm=arm, corpus=corpus, **tags, seeds=len(panel), **means, seed_sd_pp=sd,
                                    low_pp=float(lo[i]), high_pp=float(hi[i])))
    return summary, values, weights, models


def html(rows, completed, total):
    template = Path(__file__).with_name("report.html").read_text()
    sections = []
    for corpus in sorted({r["corpus"] for r in rows}):
        lines = []
        panel = {arm: {r["method"]: r for r in rows if r["corpus"] == corpus and r["arm"] == arm}
                 for arm in ("full", "selected")}
        display = panel["full"] or panel["selected"]
        n = display["counts"]
        for method, row in sorted(display.items(), key=lambda p: -p[1]["top1"]):
            cells = []
            for group in ("selected", "full"):
                cells.append(f'{panel[group][method]["top1"]:.2%}' if panel[group] else '–')
            delta = row["gain_pp"]
            cls = "up" if delta > 0 else "down" if delta < 0 else ""
            lines.append(f'<tr><th>{escape(method)}</th><td>{cells[0]}</td><td>{cells[1]}</td>'
                         f'<td>{row["top3"]:.2%}</td><td class="{cls}">{delta:+.2f}</td>'
                         f'<td>{row["low_pp"]:+.2f} to {row["high_pp"]:+.2f}</td></tr>')
        arm = "Full" if panel["full"] else "Selected"
        sections.append(f'<details open><summary>{escape(corpus)} · {n["n"]:,} gaps across {n["parents"]:,} sources</summary>'
                        f'<p>{arm} · {n["seeds"]} seed(s) · {n["unseen"]:,} unseen answers</p>'
                        f'<div><table><thead><tr><th>Method</th><th>Selected</th><th>Full</th><th>{arm} top 3</th>'
                        '<th>Gain (pp)</th><th>95% interval (pp)</th></tr></thead>'
                        f'<tbody>{"".join(lines)}</tbody></table></div></details>')
    return template.replace("{{progress}}", f"{completed} / {total}").replace("{{sections}}", "\n".join(sections))


def render(output, plan, results):
    tables = combine(results)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        stage = Path(directory)
        for name, table in zip(("summary", "seeds", "usage", "models"), tables, strict=True):
            if table:
                csv_write(stage / (name + ".csv"), table, list(table[0]))
        count = len(results)
        total = len(plan["jobs"])
        (stage / "index.html").write_text(html(tables[0], count, total), encoding="utf-8")
        for file in stage.iterdir():
            os.replace(file, output / file.name)
    json_write(output / "progress.json", dict(status="COMPLETED_DEVELOPMENT" if total == count else "IN_PROGRESS",
               planned=total, completed=count, pending=[k for k in plan["jobs"] if k not in results],
               reserved_test_evaluated=False))
