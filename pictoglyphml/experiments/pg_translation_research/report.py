"""Compare like-for-like predictions and distinguish missing evidence from zero credit."""
import json
from collections import defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from ..pg_context_learning.report import ARM, SUMMARY, _atomic, _csv, _summarise, _table
from .study import PHASES

NOTES = {
    "P35": "Canopus word offsets are provisional. Both directions use the same 29 original and 63 new proposals. The 46 direct and 17 contextual proposals still need independent review.",
    "P36": "Rosetta supplies the source phrase and the paired section. Rank candidate target windows of one to eight words. Multi includes every group other than one-to-one.",
    "P37": "The 4,966 strict Ugarit links test Greek with Latin, English and Brazilian Portuguese. They provide a separate benchmark for the method.",
    "P38": "The 787 English–Portuguese correspondences are derived via Greek. They test consistency with the annotated pivot. Independent bilingual judgements would provide stronger evidence.",
    "P39": "Royal decrees replay P31. I.Sicily tests genre exclusion separately in Greek to English. Compare with a random sample of the same size. Only three legal queries are available.",
    "P40": "Rank modern translations. Inspect the change after removing period, locality, material or document type, and compare against shuffled metadata. Catalogue locality and date describe records.",
    "P41": "Learn weights on held sections within Rosetta training data. On Canopus compare adaptive weighting with equal and learned constant weights. Omission scores remove a signal at prediction time. A separate I.Sicily study learns when to mix catalogue and text scores.",
    "P42": "Match anonymous Rosetta tokens using recurrence across paired sections. Compare with position and rotated pairings. Segmentation and paired sections are supplied. This measures correspondence recovery only.",
}
FOCUS = {
    "P35": ("canopus-all-DG", "top1", "subword_position", "position"),
    "P36": ("rosetta-multi-DG", "top1", "phrase_structure", "structure"),
    "P37": ("ugarit-grc-eng", "top1", "direct_position", "position"),
    "P38": ("derived-eng-por", "top1", "fusion_position", "direct_position"),
    "P39": ("sicily-greek-english-funerary", "mrr", "genre_excluded", "size_matched_random"),
    "P40": ("sicily-greek-english", "mrr", "combined", "text_only"),
    "P41": ("canopus-all-DG", "top1", "adaptive", "equal"),
    "P42": ("anonymous-DG", "top1", "recurrence_position", "position"),
}
COLUMNS = ("phase", "dataset", "metric", "n", "method", "control", "selected_mean", "full", "full_control", "full_gain")


def focus(rows):
    index = {(r["phase"], r["dataset"], r["metric"], r["method"]): r for r in rows if r["status"] == "COMPLETE"}
    for phase, (dataset, metric, method, baseline) in FOCUS.items():
        chosen = index.get((phase, dataset, metric, method))
        control = index.get((phase, dataset, metric, baseline))
        if chosen and control and (chosen["eval_sha256"], chosen["n"]) == (control["eval_sha256"], control["n"]):
            yield dict(phase=phase, dataset=dataset, metric=metric, n=chosen["n"], method=method, control=baseline,
                       selected_mean=chosen["selected_mean"], full=chosen["full"], full_control=control["full"],
                       full_gain=chosen["full"] - control["full"])


PAIRED = ("arm", "direction", "panel", "n", "method", "p35_subword_position", "p41_score",
          "improved", "declined", "tied", "net_correct", "gain_pp")


def paired(output, results, arms):
    """Count wins and losses for P41 on the exact P35 positions, before averaging."""
    def read(path):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)

    for arm in arms:
        p35, p41 = f"P35-{arm}", f"P41-{arm}"
        if not {p35, p41}.issubset(results):
            continue
        def panel(path, baseline):
            scores = {}
            for r in read(path):
                if baseline and r["method"] != "subword_position":
                    continue
                if baseline:
                    a, b = int(r["d_index"]), int(r["g_offset"])
                    i, j = (a, b) if r["direction"] == "DG" else (b, a)
                    passage = r["id"]
                else:
                    i, j, passage = r["source"], r["expected"], r["passage"]
                key = r["direction"], r["panel"], passage, i, j
                if key in scores:
                    raise ValueError("Repeated Canopus decision")
                scores[key] = r["top1"] if baseline else r["methods"]
            return scores

        original = panel(output / p35 / "word-probes.jsonl", True)
        gate = panel(output / p41 / "weights.jsonl", False)
        if original.keys() != gate.keys() or len(original) != 184:
            raise ValueError("Inconsistent P35 and P41 word panels")
        for direction in ("DG", "GD"):
            for name in ("original", "new", "all"):
                keys = [k for k in original if k[0] == direction and (name == "all" or (name == "original") == (k[1] == "original"))]
                for method in ("equal", "constant", "adaptive"):
                    n = len(keys)
                    diff = [gate[k][method]["top1"] - original[k] for k in keys]
                    improved = sum(d > 0 for d in diff)
                    declined = sum(d < 0 for d in diff)
                    yield dict(arm=arm, direction=direction, panel=name, n=n, method=method,
                               p35_subword_position=sum(original[k] for k in keys) / n,
                               p41_score=sum(gate[k][method]["top1"] for k in keys) / n,
                               improved=improved, declined=declined, tied=n-improved-declined,
                               net_correct=sum(diff), gain_pp=sum(diff) * 100 / n)


def _html(output, plan, progress, summaries):
    page = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>PictoGlyph · Translation studies</title>
<style>
body{max-width:71rem;margin:2rem auto;padding:0 1rem;color:#183545;background:#f6f8fa;font:16px/1.5 system-ui}
h2{border-top:2px solid #147667;padding-top:1rem;margin-top:2rem}h3{margin-bottom:.3rem}
a,.COMPLETE{color:#08635a}a{margin-right:.7rem}.BLOCKED_DATA,.UNPAIRED,.loss{color:#923816}
table{width:100%;background:white;font-size:.9rem;font-variant-numeric:tabular-nums;border-collapse:collapse}
td,th{padding:.45rem;text-align:right;border-bottom:1px solid #dce5e7}th:first-child,td:last-child{text-align:left}
thead{background:#dce5e7}div{overflow:auto}summary{cursor:pointer;padding:.45rem 0}small{overflow-wrap:anywhere}
</style><main><strong>PICTOGLYPH · LOCAL DEVELOPMENT REPORT</strong><h1>Recovering translation links</h1>""",
            f'<p>{progress["completed"]} of {progress["planned"]} arms verified · Public editions · {escape(plan["device"])} · Reserved tests untouched</p>',
            '<a href="highlights.csv">Overview</a><a href="summary.csv">Comparisons</a><a href="arms.csv">Individual arms</a><a href="progress.json">Progress and workers</a>',
            '<p>One comparison per phase, shown once all four arms match. H indicates hieroglyphic Egyptian, D Demotic Egyptian and G Ancient Greek. DG reads from Demotic to Greek.</p>',
            '<div><table><thead><tr><th>Phase<th>Panel<th>Measure<th>N<th>Method<th>Selected<th>Full<th>Full control<th>Difference</tr></thead><tbody>']
    for r in focus(summaries):
        colour = "loss" if r["full_gain"] < 0 else "COMPLETE"
        page.append(f'<tr><th><a href="#{r["phase"]}">{r["phase"]}</a><td>{r["dataset"]}<td>{r["metric"]}<td>{r["n"]}'
                    f'<td>{r["method"]}<td>{r["selected_mean"]:.4f}<td>{r["full"]:.4f}<td>{r["control"]} {r["full_control"]:.4f}'
                    f'<td class="{colour}">{r["full_gain"]:+.4f}</tr>')
    page.append('</tbody></table></div><p>Difference above is full minus its control. In the detailed tables Δ is full minus the mean of three overlapping selected samples. SD describes variation across samples. Scores are fractions. MRR is mean reciprocal rank. Missing comparisons are excluded.</p>')
    for phase in plan["phases"]:
        page.append(f'<h2 id="{phase}">{phase} · {PHASES[phase]}</h2><p>{NOTES[phase]}</p>')
        if phase == "P35" and "P35-full" in progress["workers"]:
            page.append('<a href="P35-full/review.html">Review proposed matches without scores</a><a href="P35-full/evidence.html">Inspect predictions</a>')
        if phase == "P41":
            page.append('<a href="paired-gains.csv">Compare equal, constant and adaptive weights with P35 on each arm</a>')
        panels = defaultdict(lambda: defaultdict(list))
        for row in summaries:
            if row["phase"] == phase:
                panels[row["dataset"]][row["metric"]].append(row)
        if not panels:
            page.append("<p>Waiting for results.</p>")
        for name, metrics in panels.items():
            page.append(f"<h3>{escape(name)}</h3>")
            for metric, rows in metrics.items():
                opened = " open" if FOCUS[phase][:2] == (name, metric) or any(r["status"] == "BLOCKED_DATA" for r in rows) else ""
                page.append(f"<details{opened}><summary>{escape(metric)}</summary>{_table(rows)}</details>")
        for arm in plan["arms"]:
            folder = f"{phase}-{arm}"
            if folder in progress["workers"]:
                links = [f'<a href="{quote(folder)}/{quote(p.name)}">{escape(p.name)}</a>'
                         for p in sorted((output / folder).glob("*")) if p.is_file() and not p.name.startswith(".")]
                page.append(f'<small>{escape(arm)} · {" ".join(links)}</small><br>')
    page.append("""<h2>Sources and adapted material</h2>
<a href="plan.json">Versions and checksums</a>
<a href="https://github.com/digitalRosettaStoneProject/Ugarit-XML-Files">Digital Rosetta Stone Project</a>
<a href="https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-demotic-v18-premium">TLA Demotic</a>
<a href="https://huggingface.co/datasets/GBaker/I.PHI">I.PHI</a>
<a href="https://github.com/UgaritAlignment/Alignment-Gold-Standards">Ugarit gold standards, Palladino et al.</a>
Filtered and grouped links under <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>
<a href="https://github.com/ISicily/ISicily">I.Sicily</a> · Adapted Greek editions by Jonathan Prag and contributing editors,
University of Oxford. Normalised and grouped for scoring under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>""")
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
    _atomic(output / "paired-gains.csv", _csv(PAIRED, paired(output, results, plan["arms"])))
    _atomic(output / "highlights.csv", _csv(COLUMNS, focus(summaries)))
    _atomic(output / "summary.csv", _csv(SUMMARY, summaries))
    _atomic(output / "index.html", html)
    _atomic(output / "progress.json", json.dumps(progress, indent=2, allow_nan=False) + "\n")
