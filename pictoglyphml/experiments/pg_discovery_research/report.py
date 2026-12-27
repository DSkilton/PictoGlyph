"""Compare matched cases and show the evidence behind each development experiment."""
import json
from collections import defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from ..pg_context_learning.report import ARM, SUMMARY, _atomic, _csv, _summarise, _table
from .study import PHASES

FOCUS = {
    "P51": ("sicily-greek-window4", "top1", "context", "shuffled"),
    "P52": ("sicily-greek-discovery", "top1", "discovered", "frequency"),
    "P53": ("sicily-greek-fusion", "top1", "combined", "visual"),
    "P54": ("sicily-greek-variants", "top1", "linked", "shuffled_links"),
    "P55": ("sicily-greek-evolution", "top1", "combined", "previous"),
    "P56": ("sicily-greek-gate", "top1", "adaptive", "combined"),
}
NOTES = {
    "P51": "Hide interior signs in equal four-sign windows. Compare training on the true order, shuffling within windows and retaining natural boundaries. The secondary two-class check tests whether the boundary rule alone can reproduce the reference split.",
    "P52": "Choose the number of groups using separate training folds, then test on untouched development groups. Compare pooling with the frequency baseline AND the unpooled model. Check the group file for a search limit or a conflicting structure test. A useful grouping need not reflect grammatical classes.",
    "P53": "Can visible neighbours resolve competing visual families? These are damaged printed Greek letters rendered from transcriptions. Open evidence.html for examples, including changes that hurt.",
    "P54": "Predict using a different visual family. Open evidence.html to examine proposed links. Agreement generates candidates for review. Only the local Hiragana panel uses manuscript images.",
    "P55": "Predict a following sign from strictly earlier evidence and compare period, place, both and shuffled context. Changing use does not establish a sign’s birthplace or ancestry.",
    "P56": "Compare adaptive weights with the original fixed rule and weights learned once for all queries. The second task predicts editorial categories. Review both gains and losses in the examples.",
    "P57": "Run the same two sequence tests independently for each known script. Source units differ. Scores across different writing systems are not a league table.",
    "P58": "Use sign identifiers and catalogue order only. Compare with shuffled and unpooled predictions. These small samples can reveal repeated patterns. They cannot establish a language, reading direction, sound or meaning.",
}


def contrasts(rows):
    for phase, spec in FOCUS.items():
        yield phase, spec
    yield "P54", ("sicily-greek-variants", "top1", "linked", "uniform_other")
    yield "P54", ("hiragana-variants", "top1", "linked", "uniform_other")
    for name in ("sicily-greek-evolution", "lire-evolution"):
        yield "P55", (name, "top1", "combined", "time")
    yield "P56", ("sicily-greek-gate", "top1", "adaptive", "static")
    yield "P56", ("sicily-greek-category-gate", "balanced_accuracy", "adaptive", "form")
    for phase in ("P51", "P52", "P54", "P55"):
        dataset, *spec = FOCUS[phase]
        yield phase, (dataset.replace("sicily-greek", "hiragana" if phase == "P54" else "lire"), *spec)
    for phase, name in sorted({(r["phase"], r["dataset"]) for r in rows}):
        if phase in {"P57", "P58"} and name.endswith("-window4"):
            yield phase, (name, "top1", "context", "shuffled")
        if phase in {"P57", "P58"} and name.endswith("-discovery"):
            yield phase, (name, "top1", "discovered", "frequency")
        if phase in {"P52", "P57", "P58"} and name.endswith("-discovery"):
            yield phase, (name, "top1", "discovered", "unpooled")


COLUMNS = ("phase", "dataset", "metric", "n", "method", "control", "selected_mean", "selected_control",
           "selected_gain", "full", "full_control", "full_gain", "full_minus_selected")


def focus(rows):
    index = {(r["phase"], r["dataset"], r["metric"], r["method"]): r for r in rows if r["status"] == "COMPLETE"}
    for phase, (dataset, metric, method, baseline) in sorted(contrasts(rows)):
        chosen = index.get((phase, dataset, metric, method))
        control = index.get((phase, dataset, metric, baseline))
        if chosen and control and (chosen["eval_sha256"], chosen["n"]) == (control["eval_sha256"], control["n"]):
            yield dict(phase=phase, dataset=dataset, metric=metric, n=chosen["n"], method=method, control=baseline,
                       selected_mean=chosen["selected_mean"], selected_control=control["selected_mean"],
                       selected_gain=chosen["selected_mean"] - control["selected_mean"],
                       full=chosen["full"], full_control=control["full"], full_gain=chosen["full"] - control["full"],
                       full_minus_selected=chosen["full"] - chosen["selected_mean"])


def _html(output, plan, progress, summaries, results, standalone=False):
    scope = "Public CPU replay" if plan["public_only"] else "Local GPU study"
    page = ["""<!doctype html><html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>PictoGlyph · P51–P58</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f3ed;color:#133932;font:16px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1040px;margin:auto;padding:clamp(12px,3vw,32px)}
header,section{padding:clamp(15px,3vw,28px);background:#fffefa;margin:0 0 18px;border-radius:18px}
header{background:#113e37;color:#fff}header a{color:#cef0d9}
h1,h2{font:normal clamp(1.65rem,4vw,2.4rem)/1.16 Georgia,serif;margin:.35em 0}h1{font-size:clamp(2.2rem,6vw,3.4rem)}
h3{font-size:1rem;overflow-wrap:anywhere}a,.COMPLETE{color:#07634e}a{display:inline-block;margin:5px 14px 5px 0;text-underline-offset:3px}
.BLOCKED_DATA,.UNPAIRED,.loss{color:#9a4119}
table{border-collapse:collapse;width:100%;font-size:.87rem}td,th{padding:.42rem;text-align:right;border-bottom:1px solid #e1e6e1}
th:first-child,td:last-child{text-align:left}thead{background:#e5efe7}div{overflow:auto}summary{color:#155d50;font-weight:600;cursor:pointer;padding:.45rem 0}
small{overflow-wrap:anywhere}.letters{font-size:1.45em;border-radius:9px;background:#e4efe5;padding:.45em .8em;margin:.3em 0}
</style></head><body><main><header><b>PICTOGLYPH &nbsp; / &nbsp; P51–P58</b><h1>What can sign order reveal?</h1>""",
            f'<p>{scope} · {progress["completed"]}/{progress["planned"]} runs verified · {progress["blocked_rows"]} unavailable comparisons · {progress["unpaired_rows"]} unmatched · Reserved tests excluded</p>']
    if not standalone:
        page.append('<a href="highlights.csv">Highlights</a><a href="summary.csv">Comparisons</a><a href="arms.csv">By sample</a><a href="progress.json">Progress</a><a href="plan.json">Sources</a>')
    page.append('</header><section><h2>Matched comparisons</h2><p>Selected averages three overlapping quarter samples. Full uses all eligible training groups. Each row has the same validation cases for both sizes. Gain compares each method with its control at the same size. Scores are proportions. Multiply a gain by 100 for percentage points.</p>')
    page.append('<div><table><thead><tr><th>Study</th><th>N</th><th>Selected</th><th>Gain</th><th>Full</th><th>Control</th><th>Gain</th><th>Measure</th></tr></thead><tbody>')
    for r in focus(summaries):
        page.append(f'<tr><th><a href="#{r["phase"]}">{r["phase"]}</a><br>{escape(r["dataset"])}<br><small>{escape(r["method"])} vs {escape(r["control"])}</small></th><td>{r["n"]:,}</td>')
        for k in ("selected_mean", "selected_gain", "full", "full_control", "full_gain"):
            css = "loss" if r[k] < 0 else "COMPLETE"
            shown = format(r[k], "+.4f" if "gain" in k else ".4f")
            page.append(f'<td class="{css}">{shown}</td>')
        page.append(f'<td>{escape(r["metric"].replace("_"," "))}</td></tr>')
    page.append('</tbody></table></div><p>Top-1 gives credit for the first choice. Balanced accuracy weights categories equally. Compare methods within a row. Small changes need replication.</p></section>')
    for phase in plan["phases"]:
        page.append(f'<section id="{phase}"><small>{phase}</small><h2>{PHASES[phase]}</h2><p>{NOTES[phase]}</p>')
        for source, details in plan.get("sources", {}).get(phase, {}).items():
            if "training" in details:
                page.append(f'<p><strong>{escape(source)}</strong> · {details["training"]["full"]["groups"]:,} full training groups · {details["validation"]["groups"]:,} validation groups<br>{escape(details["credit"])}</p>')
                continue
            page.append(f'<p><strong>{escape(source)}</strong> · {escape(details["credit"])}</p>')
        panels = defaultdict(lambda: defaultdict(list))
        for row in summaries:
            if row["phase"] == phase:
                panels[row["dataset"]][row["metric"]].append(row)
        for name, metrics in panels.items():
            page.append(f'<h3>{escape(name)}</h3>')
            for key, rows in metrics.items():
                opened = " open" if key in ("top1","balanced_accuracy","groups","availability") else ""
                page.append(f'<details{opened}><summary>{escape(key)} · Δ is full minus selected</summary>{_table(rows)}</details>')
        if not standalone:
            for arm in plan["arms"]:
                folder = f"{phase}-{arm}"
                if folder not in results:
                    continue
                links = [f'<a href="{folder}/{quote(name)}">{escape(name)}</a>' for name in sorted(results[folder]["checksums"])]
                page.append(f'<small>{escape(arm)} · {" ".join(links)}</small><br>')
        page.append('</section>')
    page.append('<footer>Private development study · Adapted I.Sicily Greek texts, Jonathan Prag and contributing editors, University of Oxford, CC BY 4.0. GPU runs also include the approved LiRE Latin pilot and classical Hiragana crops from Zeng, Chau &amp; Atkins, NIJL and CODH. Public replay excludes both local releases.</footer>')
    return "\n".join(page) + "</main></body></html>"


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
    html = _html(output, plan, progress, summaries, results)
    _atomic(output / "arms.csv", _csv([*ARM, *extras], arms))
    _atomic(output / "highlights.csv", _csv(COLUMNS, focus(summaries)))
    _atomic(output / "summary.csv", _csv(SUMMARY, summaries))
    _atomic(output / "index.html", html)
    _atomic(output / "progress.json", json.dumps(progress, indent=2, allow_nan=False) + "\n")
