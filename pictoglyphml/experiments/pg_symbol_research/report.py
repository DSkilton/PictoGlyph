"""Compare matched cases and show the evidence behind each development experiment."""
import json
from collections import defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from ..pg_context_learning.report import ARM, SUMMARY, _atomic, _csv, _summarise, _table
from .study import PHASES

FOCUS = {
    "P43": ("sicily-greek-time", "profile_overlap", "recent_past", "all_past"),
    "P44": ("sicily-greek-space", "profile_overlap", "nearby", "all_sites"),
    "P45": ("sicily-greek-routes", "profile_overlap", "distance_route", "distance"),
    "P46": ("sicily-greek-clusters", "top1", "clusters", "shuffled_labels"),
    "P47": ("sicily-greek-boundaries", "balanced_accuracy", "context", "position"),
    "P48": ("sicily-greek-categories", "balanced_accuracy", "context", "position"),
    "P49": ("sicily-greek-blind", "top1", "context", "shuffled"),
    "P50": ("sicily-greek-recovery", "top1", "combined", "image_neighbours"),
}

NOTES = {
    "P43": "Does recent usage predict the letters in a later inscription? Only strictly earlier records can vote. Compare the recency rule with equal weights and rotated dates. The heatmap shows surviving attestations, which cannot establish a first invention.",
    "P44": "Do nearby sites predict letter use better than all other eligible sites? References have overlapping date ranges and exclude the same place. These are associations between catalogued records.",
    "P45": "Do modelled coastal links add information beyond distance? The ORBIS panel has very few sites. The additional matched comparison needs at least two informative groups. Neither contrast establishes trade or influence.",
    "P46": "Unlabelled training shapes form families. Only then do training labels name the clusters. Check the separate real Hiragana panel on the local GPU. The Greek panel uses rendered letters with concealed pixels and a different validation font. Similarity alone cannot identify ancestry.",
    "P47": "Predict word breaks or selected endings from visible Greek context. Compare against the lengths of visible flanks. Check what happens after excluding the largest group. These are limited tests of structure, without a general grammar model.",
    "P48": "Predict a broad editorial category from surrounding letters, with the marked span hidden. Empty contexts count as misses. Form and combined controls separately allow the spelling. An editorial category does not supply a translation.",
    "P49": "Opaque sign IDs and existing sequence boundaries are the only training input. Guess each missing interior sign. Compare original order, within-run shuffling, global shuffling and training frequency. Greek and the approved local Latin pilot are independent runs. Nothing here recovers a sign’s sound or meaning.",
    "P50": "Does adding period, locality and material help after using the image and its neighbours? Compare with omitting one field at a time and shuffling profiles. These images simulate noise and occlusion in a modern font.",
}
COLUMNS = ("phase", "dataset", "metric", "n", "method", "control", "selected_mean", "selected_control",
           "selected_gain", "full", "full_control", "full_gain", "full_minus_selected")


def focus(rows):
    index = {(r["phase"], r["dataset"], r["metric"], r["method"]): r for r in rows if r["status"] == "COMPLETE"}
    for phase, (dataset, metric, method, baseline) in FOCUS.items():
        chosen = index.get((phase, dataset, metric, method))
        control = index.get((phase, dataset, metric, baseline))
        if chosen and control and (chosen["eval_sha256"], chosen["n"]) == (control["eval_sha256"], control["n"]):
            yield dict(phase=phase, dataset=dataset, metric=metric, n=chosen["n"], method=method, control=baseline,
                       selected_mean=chosen["selected_mean"], selected_control=control["selected_mean"],
                       selected_gain=chosen["selected_mean"] - control["selected_mean"],
                       full=chosen["full"], full_control=control["full"], full_gain=chosen["full"] - control["full"],
                       full_minus_selected=chosen["full"] - chosen["selected_mean"])


def _blind(output, results):
    parts = []
    for dataset in ("sicily-greek", "lire"):
        name = dataset + "-pairs.json"
        if name not in results.get("P49-full", {}).get("checksums", {}):
            continue
        data = json.loads((output / "P49-full" / name).read_text())
        parts.append(f'<h3>Exploratory two-group split · {dataset} · full</h3>')
        parts.append('<p>The split uses the dominant direction of variation in neighbouring signs. Vowel and consonant labels are opened afterwards. Swapping group names leaves the score unchanged.</p>')
        for group in data["partition"]["context"]:
            parts.append(f'<p class="letters">{escape(" ".join(group)) or "Empty"}</p>')
        parts.append('<p>Adjusted Rand measures agreement with the two reference groups. A score of 1 means identical groups and zero is chance-adjusted agreement. Pair AUC asks how often same-class pairs rank ahead of mixed pairs. These are descriptive results on a familiar alphabet. Pairs share letters.</p>')
        for kind, draws in data["training_controls"].items():
            count = sum(row["adjusted_rand"] == 1 for row in draws)
            label = "Within each run" if kind == "within" else "Across the whole training corpus"
            parts.append(f'<p><b>{label}</b> · {count} of {len(draws)} shuffles reproduced the split in the reference labels exactly.</p>')
    return "".join(parts)


def _html(output, plan, progress, summaries, results, standalone=False):
    scope = "Public CPU replay" if plan["public_only"] else "Local GPU study"
    page = ["""<!doctype html><html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>PictoGlyph · P43–P50</title>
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
</style></head><body><main><header><b>PICTOGLYPH &nbsp; / &nbsp; P43–P50</b><h1>How much can context tell us?</h1>""",
            f'<p>{scope} · {progress["completed"]}/{progress["planned"]} runs verified · {progress["blocked_rows"]} unavailable comparisons · {progress["unpaired_rows"]} unmatched · Reserved tests excluded</p>']
    if not standalone:
        page.append('<a href="highlights.csv">Highlights</a><a href="summary.csv">Comparisons</a><a href="arms.csv">By sample</a><a href="progress.json">Progress</a><a href="plan.json">Sources</a>')
    page.append('</header><section><h2>One question per experiment</h2><p>Selected averages three overlapping quarter samples. Full uses all eligible training groups. Each row has the same validation cases for both sizes. Gain compares each method with its control at the same size. All scores below favour higher values.</p>')
    page.append('<div><table><thead><tr><th>Study</th><th>N</th><th>Selected</th><th>Gain</th><th>Full</th><th>Control</th><th>Gain</th><th>Measure</th></tr></thead><tbody>')
    for r in focus(summaries):
        page.append(f'<tr><th><a href="#{r["phase"]}">{r["phase"]}</a></th><td>{r["n"]:,}</td>')
        for k in ("selected_mean", "selected_gain", "full", "full_control", "full_gain"):
            css = "loss" if r[k] < 0 else "COMPLETE"
            shown = format(r[k], "+.4f" if "gain" in k else ".4f")
            page.append(f'<td class="{css}">{shown}</td>')
        page.append(f'<td>{escape(r["metric"].replace("_"," "))}</td></tr>')
    page.append('</tbody></table></div><p>Profile overlap compares predicted and observed letter frequencies. Top-1 gives credit for the first choice. Balanced accuracy weights categories equally. Compare methods within a row. Small changes need replication.</p></section>')
    for phase in plan["phases"]:
        dataset, metric, method, control = FOCUS[phase]
        page.append(f'<section id="{phase}"><small>{phase}</small><h2>{PHASES[phase]}</h2><p>{NOTES[phase]}</p>'
                    f'<p><b>{method}</b> versus <b>{control}</b> · {dataset} · {metric}</p>')
        if phase == "P49":
            page.append(_blind(output, results))
        panels = defaultdict(lambda: defaultdict(list))
        for row in summaries:
            if row["phase"] == phase:
                panels[row["dataset"]][row["metric"]].append(row)
        for name, metrics in panels.items():
            page.append(f'<h3>{escape(name)}</h3>')
            for key, rows in metrics.items():
                opened = " open" if key == metric or key in ("pair_auc","adjusted_rand") else ""
                page.append(f'<details{opened}><summary>{escape(key)} · Δ is full minus selected</summary>{_table(rows)}</details>')
        if not standalone:
            for arm in plan["arms"]:
                folder = f"{phase}-{arm}"
                if folder not in results:
                    continue
                links = [f'<a href="{folder}/{quote(name)}">{escape(name)}</a>' for name in sorted(results[folder]["checksums"])]
                page.append(f'<small>{escape(arm)} · {" ".join(links)}</small><br>')
        page.append('</section>')
    page.append('<footer>Private development study · Adapted I.Sicily Greek texts, Jonathan Prag and contributing editors, University of Oxford, CC BY 4.0 · ORBIS transport model. GPU runs also include the approved LiRE Latin pilot and classical Hiragana crops from Zeng, Chau &amp; Atkins, NIJL and CODH. Public replay excludes both local releases.</footer>')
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
