"""Local development comparisons across matched evaluation panels."""
import csv
import json
from collections import defaultdict
from html import escape
from io import StringIO
from math import isfinite
from pathlib import Path
from statistics import fmean, stdev
from tempfile import NamedTemporaryFile
from urllib.parse import quote

KEY = ("phase", "dataset", "metric", "method")
ARM = (*KEY, "arm", "status", "n", "train_n", "value", "eval_sha256", "reason")
SUMMARY = (*KEY, "status", "n", "selected_mean", "selected_sd", "full", "full_minus_selected", "eval_sha256", "reason")
NOTES = {
    "P31": ("Passage retrieval", "DG means Demotic Egyptian to Ancient Greek. GD reverses the direction. "
            "Compare the neural model with chance, length, lexical, combined lexical and length, and shuffled pairings. "
            "Low overlap filters queries while retaining 40 candidate passages. Canopus links are provisional."),
    "P32": ("Roles and word links", "Compare Greek editorial labels with length and shuffled controls. "
            "Rosetta word links supervise a separate ranking within supplied Canopus passages. "
            "Position alone can help. Separately, the Rosetta sign panel measures whether a proposed word occurs "
            "anywhere in a held-out line’s associated sections. The foil is the other held line seven positions away. A broad match cannot verify a translation."),
    "P33": ("Image and context", "Compare the combined score with image alone, shuffled metadata and each omitted field. "
            "Only synthetic printed Greek has neighbours. Scores on manuscript crops and simulations answer different questions."),
    "P34": ("Catalogue attribution", "Compare text and material against training priors and shuffled controls. "
            "A date inside the recorded interval has zero interval error. A region label describes the record "
            "and cannot establish a symbol’s historical origin."),
}


def _atomic(path, data):
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _csv(fields, rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _summarise(plan, results):
    selected = [a for a in plan["arms"] if a != "full"]
    groups, arms = defaultdict(dict), []
    for phase in plan["phases"]:
        for arm in plan["arms"]:
            key = f"{phase}-{arm}"
            if key not in results:
                continue
            result = results[key]
            if (phase, arm) != (result["phase"], result["arm"]) or not result["rows"]:
                raise ValueError(f"Invalid completed arm {key}")
            for item in result["rows"]:
                row = {"status": "COMPLETE", **item, "phase": phase, "arm": arm}
                group = groups[tuple(row[k] for k in KEY)]
                if arm in group:
                    raise ValueError(f"Duplicate arm metric in {key}")
                if row["status"] == "COMPLETE" and (not row["eval_sha256"] or row["n"] < 1
                                                     or row["value"] is None or not isfinite(row["value"])):
                    raise ValueError(f"Invalid completed metric in {key}")
                if row["status"] != "COMPLETE":
                    row["value"] = None
                group[arm] = row
                arms.append(row)
    summaries = []
    for key, group in sorted(groups.items()):
        cohorts = {(row["n"], row["eval_sha256"]) for row in group.values()}
        n, digest = next(iter(cohorts)) if len(cohorts) == 1 else (None, None)
        missing = [a for a in plan["arms"] if a not in group]
        reasons = {row.get("reason") for row in group.values() if row.get("reason")}
        status = "PENDING" if missing else "COMPLETE"
        if any(f"{key[0]}-{a}" in results for a in missing):
            reasons.add("Metric unavailable in a completed arm")
            status = "BLOCKED_DATA"
        if any(r["status"] != "COMPLETE" for r in group.values()):
            status = "BLOCKED_DATA"
        elif len(cohorts) > 1:
            status = "UNPAIRED"
            reasons.add("Evaluation identities or counts differ")
        scores = [group.get(arm, {}).get("value") for arm in selected]
        matched = digest and None not in scores
        mean = fmean(scores) if matched else None
        full = group.get("full", {}).get("value")
        summaries.append(dict(zip(KEY, key), status=status, n=n, eval_sha256=digest,
                              selected_mean=mean, selected_sd=stdev(scores) if matched and len(scores) > 1 else None,
                              full=full, full_minus_selected=full - mean if status == "COMPLETE" else None,
                              reason=" · ".join(sorted(reasons))))
    return arms, summaries


def _table(rows):
    html = ['<div><table><thead><tr><th>Method<th>N<th>Selected<th>SD<th>Full<th>Δ<th>Status</tr></thead><tbody>']
    for row in rows:
        html.append(f'<tr><th>{escape(row["method"])}</th><td>{row["n"] if row["n"] is not None else "—"}</td>')
        for field in ("selected_mean", "selected_sd", "full", "full_minus_selected"):
            value = row[field]
            shown = "—" if value is None else format(value, "+.4f" if field == "full_minus_selected" else ".4f")
            html.append(f"<td>{shown}</td>")
        status = row["status"]
        html.append(f'<td class="{status}">{status} {escape(row["reason"])}</td></tr>')
    return "".join(html) + "</tbody></table></div>"


def _html(output, plan, progress, summaries):
    mode = "Public inputs only" if plan["public_only"] else "Public and local inputs"
    page = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>PictoGlyph · Context learning</title>
<style>
body{max-width:66rem;margin:2rem auto;padding:0 1rem;color:#183545;background:#f6f8fa;font:16px/1.5 system-ui}
h2{border-top:2px solid #147667;padding-top:1rem;margin-top:2rem}h3{margin-bottom:.3rem}
a,.COMPLETE{color:#08635a}a{margin-right:.7rem}.BLOCKED_DATA,.UNPAIRED{color:#923816}
table{width:100%;background:white;font-size:.9rem;font-variant-numeric:tabular-nums;border-collapse:collapse}
td,th{padding:.45rem;text-align:right;border-bottom:1px solid #dce5e7}th:first-child,td:last-child{text-align:left}
thead{background:#dce5e7}div{overflow:auto}summary{cursor:pointer;padding:.45rem 0}small{overflow-wrap:anywhere}
</style><main><strong>PICTOGLYPH · PRIVATE DEVELOPMENT REPORT</strong><h1>Learning from context</h1>""",
            f'<p>{progress["completed"]} of {progress["planned"]} arms complete · {mode} · {escape(plan["device"])} · Reserved tests untouched</p>',
            '<a href="summary.csv">Comparisons</a><a href="arms.csv">Individual arms</a><a href="progress.json">Progress and workers</a>',
            '<p>Selected gives the mean and sample SD across overlapping samples. Full uses all eligible training data. '
            'Δ is full minus selected on identical evaluation cases. Scores are fractions except date errors in years, '
            'where lower is better. Dashes indicate unavailable values. Blocked rows are excluded from comparisons.</p>']
    for phase in plan["phases"]:
        title, note = NOTES[phase]
        page.append(f"<h2>{phase} · {title}</h2><p>{note}</p>")
        panels = defaultdict(lambda: defaultdict(list))
        for row in summaries:
            if row["phase"] == phase:
                panels[row["dataset"]][row["metric"]].append(row)
        if not panels:
            page.append("<p>Waiting for results.</p>")
        for name, metrics in panels.items():
            page.append(f"<h3>{escape(name)}</h3>")
            for metric, rows in metrics.items():
                opened = " open" if metric in ("top1", "interval_mae_years") else ""
                page.append(f"<details{opened}><summary>{escape(metric)}</summary>{_table(rows)}</details>")
        if (output / f"{phase}-full/evidence.html").is_file() and f"{phase}-full" in progress["workers"]:
            page.append(f'<p><b><a href="{phase}-full/evidence.html">Inspect individual decisions on the full run →</a></b></p>')
        for arm in plan["arms"]:
            folder = f"{phase}-{arm}"
            if folder in progress["workers"]:
                links = [f'<a href="{quote(folder)}/{quote(p.name)}">{escape(p.name)}</a>'
                         for p in sorted((output / folder).glob("*")) if p.is_file() and not p.name.startswith(".")]
                if links:
                    page.append(f'<small>{escape(arm)} · {" ".join(links)}</small><br>')
    page.append("""<h2>Sources</h2>
<a href="https://github.com/digitalRosettaStoneProject/Ugarit-XML-Files">Digital Rosetta Stone Project</a>
<a href="https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-demotic-v18-premium">TLA Demotic</a>
<a href="https://huggingface.co/datasets/GBaker/I.PHI">I.PHI</a>
<a href="https://github.com/ISicily/ISicily">I.Sicily</a> · Adapted Greek editions by Jonathan Prag and contributing editors,
University of Oxford. Normalised and grouped for scoring under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>""")
    if not plan["public_only"]:
        page.append('<p><a href="https://doi.org/10.5281/zenodo.7577788">LiRE</a><a href="https://doi.org/10.5281/zenodo.18765466">Hiragana</a></p>')
    return "\n".join(page) + "</main></html>"


def write(output: Path, plan: dict, results: dict):
    planned = {f"{phase}-{arm}" for phase in plan["phases"] for arm in plan["arms"]}
    if results.keys() - planned:
        raise ValueError("Unknown arm")
    arms, summaries = _summarise(plan, results)
    progress = dict(status="COMPLETED_DEVELOPMENT" if len(planned) == len(results) else "IN_PROGRESS",
                    planned=len(planned), completed=len(results), pending=sorted(planned - results.keys()),
                    workers={key: result.get("worker") for key, result in results.items()},
                    blocked_rows=sum(row["status"] == "BLOCKED_DATA" for row in summaries),
                    unpaired_rows=sum(row["status"] == "UNPAIRED" for row in summaries), reserved_test_evaluated=False)
    extras = sorted({k for row in arms for k in row} - set(ARM))
    html = _html(output, plan, progress, summaries)
    _atomic(output / "arms.csv", _csv([*ARM, *extras], arms))
    _atomic(output / "summary.csv", _csv(SUMMARY, summaries))
    _atomic(output / "index.html", html)
    _atomic(output / "progress.json", json.dumps(progress, indent=2, allow_nan=False) + "\n")
