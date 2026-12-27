"""Compare matched cases and show the evidence behind each development experiment."""
import json
from collections import defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from ..pg_context_learning.report import ARM, SUMMARY, _atomic, _csv, _summarise, _table
from .study import PHASES

FOCUS = {"P59": ("linear-a-robust", "top1", "context", "shuffled")}
NOTES = {
    "P59": "Hide each interior sign in four-sign windows. Exclude entire training objects sharing a window (exact) or matching at least three of the four aligned slots (guarded). The synthetic sequence follows a mechanical rule. Its predictability alone cannot imply language.",
    "P60": "Can a sign’s identity predict whether it opens, closes or sits inside a run? Compare with length alone and shuffled order. A position is not a grammatical role.",
    "P61": "Find short strings supported by several training measures and test their coverage on other objects. Each object has equal weight. A recurring string could be a formula, a label or part of a longer unit.",
    "P62": "Rank Linear B candidates from patterns of use, with catalogue correspondences held back for scoring. The separate font comparison may reflect modern editorial conventions. Neither test establishes a sound value.",
    "P63": "Measure how well the preceding token predicts a recorded quantity or fraction. Separately check whether the last integer equals the sum of earlier entries. The arithmetic check is fixed across samples. Inspect the recurring markers and counterexamples in the audit.",
    "P64": "Can sign usage predict an object’s catalogue information? Each known category has equal weight. New-site rows remove the query site from training. Recorded periods and sites are evidence about objects, not a sign’s origin.",
    "P65": "Compare neighbours, object metadata and, where available, synthetic damaged print. Compare combined with the strongest available single input as well as the same inputs without metadata. Review files show competing signs and the contribution of each clue. Scores are not probabilities.",
    "P66": "Test whether anonymous sequences recover known boundaries, families or editorial roles. AUC measures ranking, with 0.5 indicating chance. Each task needs separate evidence before being extended to undeciphered material.",
}


def contrasts(rows):
    for phase, name in sorted({(r["phase"], r["dataset"]) for r in rows}):
        if phase == "P59":
            controls = ["shuffled"]
            if name.startswith(("linear-a-", "indus-")):
                controls.extend(("slot_shuffle", "position_length"))
            for control in controls:
                yield phase, (name, "top1", "context", control)
        elif phase == "P60":
            for control in ("shuffled", "length_only"):
                yield phase, (name, "balanced_accuracy", "role_profile", control)
        elif phase == "P61":
            yield phase, (name, "equal_group_coverage", "consensus", "shuffled")
        elif phase == "P62":
            if name.endswith("-font"):
                yield phase, (name, "top3", "shape", "random")
            else:
                for control in ("shuffled", "frequency"):
                    yield phase, (name, "top3", "profile", control)
        elif phase == "P63":
            if name.endswith("-arithmetic"):
                yield phase, (name, "exact", "prefix_sum", "permuted")
            else:
                for control in ("shuffled", "frequency"):
                    yield phase, (name, "average_precision", "context", control)
        elif phase == "P64":
            for control in ("prior", "shuffled"):
                yield phase, (name, "balanced_accuracy", "profile", control)
        elif phase == "P65":
            for control in ("shape", "neighbours", "shape_neighbours", "shuffled_metadata"):
                yield phase, (name, "top1", "combined", control)
        elif phase == "P66":
            metric = "boundary_auc" if name.endswith("-boundaries") else "pair_auc"
            yield phase, (name, metric, "context", "shuffled")


INTERVALS = ("phase", "dataset", "arm", "parents", "control", "gain", "lower95", "upper95", "resamples")


def intervals(output, results):
    for folder, result in sorted(results.items()):
        phase = result["phase"]
        if phase not in ("P59", "P60", "P61"):
            continue
        for file in sorted(result["checksums"]):
            if not file.endswith(".json"):
                continue
            audit = json.loads((output / folder / file).read_bytes())
            key = {"P59":"paired_top1", "P60":"paired_balanced_accuracy", "P61":"paired_equal_group_coverage"}[phase]
            record = audit.get("subsets", {}).get("all", {}) if phase == "P59" else audit
            for control, pair in record.get(key, {}).items():
                lower, upper = pair["interval95"] or ("", "")
                yield dict(phase=phase, dataset=file[:-5], arm=result["arm"], parents=pair["parents"],
                           control=control, gain=pair["gain"], lower95=lower, upper95=upper, resamples=pair["resamples"])


def opening(summaries, estimates):
    page = ['<section><h2>Linear A and Indus</h2><p>Full training results against shuffled order. The ranges show 95% paired bootstrap intervals for the gain, resampling validation objects together with all their queries. These are exploratory estimates.</p>']
    page.append('<div class="cards">')
    index = {(r["phase"], r["dataset"]):r for r in focus(summaries) if r["control"] == "shuffled"}
    for prefix, script in (("linear-a", "Linear A"), ("indus", "Indus")):
        for key, title in (("guarded", "Sign recovery after excluding near matches"), ("roles", "Position in a run, balanced accuracy"), ("segments", "Coverage of recurring strings")):
            dataset = prefix + "-" + key
            for r in estimates:
                if r["arm"] != "full" or r["dataset"] != dataset or r["control"] != "shuffled":
                    continue
                score = index.get((r["phase"], dataset))
                if not score:
                    continue
                interval = "Interval unavailable"
                if r["lower95"] != "":
                    interval = f'{100*r["lower95"]:+.2f} to {100*r["upper95"]:+.2f} pp'
                page.append(f'<article><a href="#{r["phase"]}">{r["phase"]}</a><b>{script}</b> · {title}<br>{score["full"]:.2%} vs {score["full_control"]:.2%} · {100*r["gain"]:+.2f} pp<br><small>{r["parents"]} validation groups · {interval}</small></article>')
    if len(page) == 2:
        page.append("<p>Waiting for the first matched comparisons.</p>")
    return "".join(page) + "</div></section>"


def more_questions(summaries):
    scores = {(r["dataset"], r["metric"], r["method"]): r for r in summaries if r["status"] == "COMPLETE"}
    rows = (
        ("P59", "Mechanical rule", "synthetic-checksum-robust", "top1", "context", "shuffled",
         "A deterministic sequence can also score well. Predictability alone cannot identify a language."),
        ("P62", "Linear A to B", "linear-a-to-b", "top3", "profile", "frequency",
         "Top three catalogue matches using patterns of use versus frequency alone. The font test is separate."),
        ("P63", "Linear A totals", "linear-a-arithmetic", "exact", "prefix_sum", "permuted",
         "How often does a final integer equal the sum of earlier entries? The comparison randomises which number comes last."),
        ("P64", "Linear A object type", "linear-a-object", "balanced_accuracy", "profile", "prior",
         "Balanced accuracy from sign usage versus the most frequent training category."),
        ("P64", "Linear A object type at a new site", "linear-a-object-new-site", "balanced_accuracy", "profile", "prior",
         "The training set excludes the site of the object being classified."),
        ("P65", "Indus sign recovery", "indus-evidence", "top1", "combined", "neighbours",
         "Adding the recorded seal motif to the two neighbours. This comparison has no images."),
        ("P65", "Linear A sign recovery", "linear-a-evidence", "top1", "combined", "shape",
         "Adding neighbours and metadata to synthetic damaged type. No photographs enter this comparison."),
        ("P66", "Greek sign families", "sicily-greek-blind-families", "pair_auc", "context", "shuffled",
         "Do the signs form vowel and consonant groups? Pair AUC is 0.5 at chance."),
        ("P66", "Greek editorial roles", "sicily-greek-blind-roles", "pair_auc", "context", "shuffled",
         "Can the first signs of two annotated spans identify whether their categories match? Pairs can share objects."),
    )
    items = []
    for phase, title, dataset, key, method, control, explanation in rows:
        a, b = (scores.get((dataset, key, m)) for m in (method, control))
        if not a or not b or (a["n"], a["eval_sha256"]) != (b["n"], b["eval_sha256"]):
            continue
        fmt = ".4f" if key.endswith("_auc") else ".2%"
        items.append(f'<article><a href="#{phase}">{phase}</a><b>{title}</b><br>'
                     f'{a["full"]:{fmt}} vs {b["full"]:{fmt}} · n = {a["n"]:,}<br><small>{explanation}</small></article>')
    if not items:
        return ""
    return '<section><h2>What else can the signs tell us?</h2><p>Full results are shown first, followed by the control.</p><div class="cards">' + ''.join(items) + '</div></section>'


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


def _html(output, plan, progress, summaries, results, standalone=False, estimates=None):
    estimates = list(intervals(output, results)) if estimates is None else estimates
    scope = "Public CPU replay" if plan["public_only"] else "Local GPU study"
    page = ["""<!doctype html><html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>PictoGlyph · P59–P66</title>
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
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(270px,100%),1fr));gap:12px}
article{padding:14px 16px;border-radius:12px;background:#edf4ee;border-left:4px solid #71a692}
article a{font-weight:700;margin:0 8px 0 0}article small{color:#3a5e53;line-height:1.3;display:block;margin-top:6px}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:1em 0}nav a{border:1px solid #618b80;padding:4px 9px;margin:0;border-radius:7px}
section{scroll-margin:12px}a:hover{color:#cc732e}#comparisons th{min-width:100px}#comparisons th:first-child{min-width:210px}
</style></head><body><main id="top"><header><b>PICTOGLYPH &nbsp; / &nbsp; P59–P66</b><h1>Which patterns survive the controls?</h1>""",
            f'<p>{scope} · {progress["completed"]}/{progress["planned"]} runs verified · {progress["blocked_rows"]} unsupported metric rows · {progress["unpaired_rows"]} unmatched · Reserved tests excluded</p>']
    page.append('<nav>' + ''.join(f'<a href="#{p}">{p}</a>' for p in plan["phases"]) + '<a href="#comparisons">All comparisons</a></nav>')
    if not standalone:
        page.append('<a href="highlights.csv">Highlights</a><a href="summary.csv">Comparisons</a><a href="arms.csv">By sample</a><a href="progress.json">Progress</a><a href="plan.json">Sources</a>')
        page.append('<a href="intervals.csv">Uncertainty</a><a href="aegean-indus.csv">Linear A and Indus</a>')
    page.append('</header>' + opening(summaries, estimates) + more_questions(summaries))
    page.append('<section id="comparisons"><h2>Matched comparisons</h2><p>Selected averages three overlapping quarter samples. Full uses all eligible training groups. Each row has the same validation cases for both sizes. Gain compares each method with its control at the same size. Multiply a change in accuracy or coverage by 100 for percentage points. AUC and average precision use a 0–1 scale.</p>')
    page.append('<details><summary>Show all paired results</summary><div><table><thead><tr><th>Study</th><th>N</th><th>Selected</th><th>Gain</th><th>Full</th><th>Control</th><th>Gain</th><th>Measure</th></tr></thead><tbody>')
    for r in focus(summaries):
        page.append(f'<tr><th><a href="#{r["phase"]}">{r["phase"]}</a><br>{escape(r["dataset"])}<br><small>{escape(r["method"])} vs {escape(r["control"])}</small></th><td>{r["n"]:,}</td>')
        for k in ("selected_mean", "selected_gain", "full", "full_control", "full_gain"):
            css = "loss" if r[k] < 0 else "COMPLETE"
            shown = format(r[k], "+.4f" if "gain" in k else ".4f")
            page.append(f'<td class="{css}">{shown}</td>')
        page.append(f'<td>{escape(r["metric"].replace("_"," "))}</td></tr>')
    page.append('</tbody></table></div></details><p>Top-1 gives credit for the first choice. Balanced accuracy weights categories equally. Compare methods within a row. Small changes need replication.</p></section>')
    for phase in plan["phases"]:
        page.append(f'<section id="{phase}"><small>{phase} &nbsp; · &nbsp; <a href="#top">Top</a></small><h2>{PHASES[phase]}</h2><p>{NOTES[phase]}</p>')
        for source, details in plan.get("sources", {}).get({"P59":"P58", "P60":"P57", "P63":"quantities"}.get(phase, phase), {}).items():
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
                opened = ""
                page.append(f'<details{opened}><summary>{escape(key)} · Δ is full minus selected</summary>{_table(rows)}</details>')
        if not standalone:
            for arm in plan["arms"]:
                folder = f"{phase}-{arm}"
                if folder not in results:
                    continue
                links = [f'<a href="{folder}/{quote(name)}">{escape(name)}</a>' for name in sorted(results[folder]["checksums"])]
                page.append(f'<small>{escape(arm)} · {" ".join(links)}</small><br>')
        page.append('</section>')
    page.append('<footer>Private development study · Adapted I.Sicily Greek texts, Jonathan Prag and contributing editors, University of Oxford, CC BY 4.0. GPU runs also include the approved LiRE Latin pilot. Public replay excludes LiRE. Linear A and B print uses Google Fonts Noto Sans Linear A and B (SIL OFL).</footer>')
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
    estimates = list(intervals(output, results))
    html = _html(output, plan, progress, summaries, results, estimates=estimates)
    _atomic(output / "intervals.csv", _csv(INTERVALS, estimates))
    _atomic(output / "aegean-indus.csv", _csv(COLUMNS, (r for r in focus(summaries) if r["dataset"].startswith(("linear-a-", "indus-")))))
    _atomic(output / "arms.csv", _csv([*ARM, *extras], arms))
    _atomic(output / "highlights.csv", _csv(COLUMNS, focus(summaries)))
    _atomic(output / "summary.csv", _csv(SUMMARY, summaries))
    _atomic(output / "index.html", html)
    _atomic(output / "progress.json", json.dumps(progress, indent=2, allow_nan=False) + "\n")
