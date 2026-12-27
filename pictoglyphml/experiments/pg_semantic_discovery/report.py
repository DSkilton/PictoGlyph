"""Evidence for and against each proposal, with separate controls and denominators."""
import json
from collections import defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from ..pg_context_learning.report import ARM, SUMMARY, _atomic, _csv, _summarise, _table
from .study import PHASES

FOCUS = {"P67": ("linear-a-totals", "exact", "ordered", "permuted")}
NOTES = {
    "P67": "Check whether an amount equals the running sum. Include exact fractions and require consistent visible qualifiers. Only labels with hits on two or more training tablets qualify for validation. The separate grand-total search was informed by HT 122.",
    "P68": "Check every eligible triple in order. Does the first amount minus the second equal the third? A matching equation alone cannot show who owed what.",
    "P69": "Rank labels by how often they occur with fractions in Linear A or in second position in neighbouring Linear B quantity pairs. Those patterns can have several explanations. No conversion factor is assumed.",
    "P70": "Use fraction adjacency in training to rank signs on held tablets. Score against the edition’s logogram annotations. A logogram can refer to many things, including people. The test does not identify a particular product.",
    "P71": "Hide one or two signs at either end. Exclude training examples with the entire same visible remainder. Compare prediction from the adjoining sign against frequency. Linear A and B use editorial groupings. Indus uses intact runs in catalogue order. Recurrence alone cannot establish grammar.",
    "P72": "Predict the final label of a list from its unnumbered heading. The narrower list-of-ones search follows the earlier inspection of HT 88. Linear B and Indus separately test opening and closing signs within words and runs.",
    "P73": "Hide one entry’s label. Compare the contribution of neighbouring labels, layout, quantities, arithmetic, site, period and findspot. Top-1 is first-choice accuracy. Ties share credit. Labels absent in training score zero.",
    "P74": "Do distinct forms with similar neighbours share a reference category? Fit anonymous profiles on training texts. Score against a small Linear B key and, separately, the editorial guide words and parts of speech in Assyrian letters. Pairs can share forms. Comparisons involving unknown forms receive half credit.",
}


def contrasts(rows):
    for phase, name in sorted({(r["phase"], r["dataset"]) for r in rows}):
        if phase in ("P67", "P68"):
            yield phase, (name, "exact", "ordered", "permuted")
            yield phase, (name, "verified_fraction", "recurrent", "shuffled")
        if phase in ("P69", "P70"):
            for control in ("shuffled", "frequency", "popularity"):
                yield phase, (name, "average_precision", "profile", control)
        if phase in ("P71", "P72"):
            yield phase, (name, "top1", "profile", "prior")
        if phase == "P73":
            for control in ("layout", "text_numbers", "without_arithmetic", "without_text", "shuffled_metadata",
                            "without_site", "without_period", "without_findspot"):
                yield phase, (name, "top1", "combined", control)
        if phase == "P74":
            for control in ("shuffled", "frequency"):
                yield phase, (name, "pair_auc", "context", control)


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


LEDGER = ("phase", "arm", "dataset", "candidate", "hypothesis", "training_objects_with_signal",
          "validation_checks", "matches", "misses", "scope", "audit")


def records(output, results):
    for folder, result in sorted(results.items()):
        phase = result["phase"]
        for name in sorted(result["checksums"]):
            if not name.endswith(".json"):
                continue
            audit = json.loads((output / folder / name).read_bytes())
            yield phase, result["arm"], name.removesuffix(".json").removeprefix(phase.lower()+"-"), audit, folder+"/"+name


EXTENSIONS = ("arm", "dataset", "standalone", "longer", "train_objects", "held_objects", "examples", "audit")


def extensions(audits):
    for phase, arm, dataset, a, path in audits:
        if phase == "P71":
            for item in a.get("extensions", []):
                yield dict(arm=arm, dataset=dataset, standalone="–".join(item["standalone"]),
                           longer="–".join(item["longer"]), train_objects=len(item["training_groups"]),
                           held_objects=len(item["held_groups"]), examples=" | ".join(item["held_groups"]), audit=path)


def ledger(audits):
    for phase, arm, dataset, a, path in audits:
        def add(label, hypothesis, parents, n, hits):
            return dict(phase=phase, arm=arm, dataset=dataset, candidate=label, hypothesis=hypothesis,
                        training_objects_with_signal=parents, validation_checks=n, matches=hits, misses=n-hits,
                        scope="exploratory" if n else "no validation occurrence", audit=path)
        if phase in ("P67","P68"):
            for x in a.get("candidates", []):
                if x["recurrent"]:
                    yield add(x["marker"], "sum" if phase == "P67" else "difference", len(x["training_exact_parents"]),
                              x["validation_n"], x["validation_exact"])
        if phase in ("P69","P70"):
            task = "logogram" if phase == "P70" else "fractional amount" if dataset.startswith("linear-a") else "second component"
            for x, y in zip(a["candidates"], a.get("candidate_checks", []), strict=True):
                if x["marker"] != y["marker"]:
                    raise ValueError("Mismatched marker")
                yield add(x["marker"], task, x["positive_parents"], y["n"], y["positives"])
        if phase == "P72":
            for x in a.get("formulas", []):
                yield add(x["opening"]+" → "+"-".join(x["closing"]), "closing given opening", len(x["training_groups"]),
                          x["validation_n"], len(x["confirmed"]))


def _arithmetic(a, phase):
    pieces = [f'<p>Full training yielded <b>{len(a["recurrent_markers"])}</b> recurring markers. '
              f'The ordered equation holds in {sum(q["exact"] for q in a["validation"])} of {len(a["validation"])} held checks across all labels.</p>']
    for x in a["candidates"]:
        if not x["recurrent"]:
            continue
        label = escape(x["marker"])
        pieces.append(f'<article><b>{label}</b> · {x["training_exact"]}/{x["training_n"]} training checks · '
                      f'{x["validation_exact"]}/{x["validation_n"]} validation checks'
                      f'<small>{x["varying_input_parents"]} training tablets still match when equal inputs are excluded. '
                      f'{len(x["scribe"]["training_hit_values"])} recorded training scribes. '
                      f'{x["site"]["supported_elsewhere_n"]} checks have independent support at other sites.</small></article>')
        pieces.append('<details><summary>Inspect matching and conflicting rows</summary>')
        for split in ("training", "validation"):
            for q in a[split]:
                if q["marker"] != x["marker"]:
                    continue
                sign = " + " if phase == "P67" else " − "
                parts = sign.join(q["numbers"][:-1])
                status = "match" if q["exact"] else "miss"
                pieces.append(f'<p><b>{escape(q["document"])}</b> · {split} · {status}<br>{escape(parts)} = {escape(q["expected"])}'
                              f' &nbsp; | &nbsp; {label} {escape(q["numbers"][-1])} <br><small>{escape(q["scribe"] or "Unknown scribe")}</small></p>')
        pieces.append('</details>')
    tree = a.get("hierarchy", {})
    for case in tree.get("grand_totals", []):
        parts = " + ".join(r["amount"] for r in case["components"])
        checks = [q for q in tree["subtotals"] if q["group"] == case["group"]]
        pieces.append(f'<article><b>{escape(case["document"])} · {escape(case["marker"])}</b><br>'
                      f'{escape(parts)} = {escape(case["expected"])} · recorded {escape(case["amount"])}'
                      f'<small>Exploratory cross-face check. {sum(q["exact"] for q in checks)} of {len(checks)} '
                      f'eligible subtotal checks on this object matched.</small></article>')
    return "".join(pieces)


def _details(phase, dataset, a):
    if phase in ("P67", "P68") and "recurrent_markers" in a:
        return _arithmetic(a, phase)
    if phase == "P71" and a.get("extensions"):
        listed = [x for x in a["extensions"] if len(x["held_groups"]) >= 2]
        parts = [f'<details><summary>{escape(dataset)} · {len(listed)} repeated longer forms</summary>'
                 '<p>Each two-sign group stands alone on at least two training objects and also occurs at the edge of a longer form on multiple validation objects. These are descriptive matches found after inspection.</p>']
        for r in listed:
            short, long = (escape("–".join(r[k])) for k in ("standalone", "longer"))
            groups = escape(", ".join(g.split(":", 1)[-1] for g in r["held_groups"][:5]))
            parts.append(f'<p><b>{short}</b> in {long}<br><small>{len(r["training_groups"])} training and {len(r["held_groups"])} validation objects · {groups}</small></p>')
        return "".join(parts) + "</details>"
    if phase == "P72":
        parts = []
        for proposal in a.get("unit_headings", []):
            marker = escape(proposal["heading"])
            parts.append(f'<h3>{marker} · headings above three or more ones</h3>')
            for split in ("training", "validation"):
                for q in proposal[split]:
                    next_label = escape(q["after_ones"]) if q["after_ones"] else "no following eligible label"
                    status = "matches count" if q["unit_sum"] else "no matching count"
                    parts.append(f'<p>{escape(q["document"])} · {split} · {q["leading_ones"]} ones → {next_label} · {status}</p>')
        return "".join(parts)
    if phase == "P73" and "metadata" in a:
        support = a["metadata"]["validation"]
        rows = [f'<p>{a["unsupported"]} of {len(a["validation"])} held labels were unseen. '
                f'The validation entries cover {len(support["period"])} recorded periods, {len(support["site"])} sites and '
                f'{len(support["findspot"])} findspots. A single period cannot test transfer through time.</p>']
        estimate = a["paired_equal_group"]["text_numbers"]
        low, high = estimate["interval95"]
        rows.append(f'<p>Adding catalogue fields changed equal-tablet accuracy by {estimate["gain"]*100:+.2f} pp. '
                    f'The exploratory 95% bootstrap interval spans {low*100:+.2f} to {high*100:+.2f} pp across {estimate["groups"]} objects.</p>')
        for direction, title in ((1, "helped"), (-1, "hurt")):
            cases = [q for q in a["validation"] if direction*(q["credits"]["combined"]-q["credits"]["text_numbers"])>0]
            rows.append(f'<details><summary>Metadata {title} on {len(cases)} queries</summary>')
            for q in cases:
                candidate = q["candidates"][0]
                parts = " · ".join(f"{k} {v:+.2f}" for k,v in candidate["terms"].items())
                rows.append(f'<p>{escape(q["document"])} row {q["row"]} · recorded {escape(q["target"])} · leading suggestion '
                            f'{escape(candidate["label"])}<br><small>Log prior {candidate["log_prior"]:.2f} · {escape(parts)}</small></p>')
            rows.append('</details>')
        return "".join(rows)
    if phase == "P74" and "forms" in a:
        parts = [f'<p>{escape(dataset)} · {a["forms"]} held forms · {a["matching_pairs"]:,} matching pairs out of {a["n"]:,}. '
                 f'{a["unsupported_pairs"]:,} pairs include an unseen form.</p>']
        if dataset == "linear-b-logograms" and a.get("strongest"):
            key = dict(a["held_references"])
            parts.append('<details><summary>Closest Linear B pairs and their reference groups</summary>')
            for q in a["strongest"]:
                x, y = q["left"], q["right"]
                verdict = "shared group" if q["same_reference"] else "different groups"
                parts.append(f'<p><b>{escape(x)} · {escape(y)}</b> · similarity {q["similarity"]:.3f}<br>'
                             f'<small>{escape(key[x])} / {escape(key[y])} · {verdict}</small></p>')
            parts.append('</details>')
        return "".join(parts)
    return ""


def _leads(phase, leads):
    data = [r for r in leads if r["phase"] == phase and r["arm"] == "full"]
    if not data:
        return ""
    out = ['<details><summary>Review all full-training candidates</summary><div><table><thead><tr><th>Source and label<th>Proposed role<th>Training objects<th>Held hits<th>Held misses</tr></thead><tbody>']
    for r in data:
        out.append(f'<tr><th><small>{escape(r["dataset"])}</small><br>{escape(r["candidate"])}</th><td>{escape(r["hypothesis"])}</td>'
                   f'<td>{r["training_objects_with_signal"]}</td><td>{r["matches"]}</td><td>{r["misses"]}</td></tr>')
    return "".join(out) + '</tbody></table></div><small>Zero hits and zero misses means no held occurrence. Training objects count those with the discovery signal.</small></details>'


def opening(summaries):
    panels = {
        "linear-a-totals": ("verified_fraction", "shuffled", "Recurrent total markers", "Confirmed hits as a share of all eligible checks"),
        "linear-a-logograms": ("average_precision", "shuffled", "Possible item signs", "Average precision against editorial logograms"),
        "linear-b-logograms": ("pair_auc", "shuffled", "Linear B categories", "Pair AUC for an analyst-defined key"),
        "cuneiform-gloss": ("pair_auc", "shuffled", "Cuneiform guide words", "Pair AUC for shared editorial glosses"),
        "indus-opening": ("top1", "prior", "Indus closing signs", "First-choice accuracy from the opening sign"),
        "linear-a-hidden-label": ("top1", "text_numbers", "Linear A label recovery", "First-choice accuracy with and without catalogue fields"),
    }
    cards = []
    for r in focus(summaries):
        spec = panels.get(r["dataset"])
        if not spec or (r["metric"],r["control"]) != spec[:2]:
            continue
        cards.append(f'<article><a href="#{r["phase"]}">{r["phase"]}</a><b>{spec[2]}</b><small>{spec[3]} · n = {r["n"]:,}</small>'
                     f'<p>Selected <b>{r["selected_mean"]:.4f}</b> · full <b>{r["full"]:.4f}</b></p>'
                     f'<div class="bars" aria-hidden="true"><i style="width:{100*r["full"]:.2f}%"></i><i style="width:{100*r["full_control"]:.2f}%"></i></div>'
                     f'Full control {r["full_control"]:.4f} · <b class="{"loss" if r["full_gain"] < 0 else "COMPLETE"}">{r["full_gain"]:+.4f}</b></article>')
    if not cards:
        return ""
    return '<section><h2>Evidence at a glance</h2><p>Each chart compares the full run in green with its control in brown on a scale from 0 to 1.</p><div class="cards">' + ''.join(cards) + '</div></section>'


def _html(output, plan, progress, summaries, results, standalone=False, audits=None):
    if audits is None:
        audits = list(records(output, results))
    leads = list(ledger(audits))
    scope = "Public CPU replay" if plan["public_only"] else "Local GPU study"
    page = ["""<!doctype html><html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>PictoGlyph · P67–P74</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f3ed;color:#133932;font:16px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1040px;margin:auto;padding:clamp(12px,3vw,32px)}
header,section{padding:clamp(15px,3vw,28px);background:#fffefa;margin:0 0 18px;border-radius:18px}
header{background:#113e37;color:#fff}header a{color:#cef0d9}p,a,article{overflow-wrap:anywhere}
h1,h2{font:normal clamp(1.65rem,4vw,2.4rem)/1.16 Georgia,serif;margin:.35em 0}h1{font-size:clamp(2.2rem,6vw,3.4rem)}
h3{font-size:1rem;overflow-wrap:anywhere}a,.COMPLETE{color:#07634e}a{display:inline-block;margin:5px 14px 5px 0;text-underline-offset:3px}
.BLOCKED_DATA,.UNPAIRED,.loss{color:#9a4119}
table{border-collapse:collapse;width:100%;font-size:.87rem}td,th{min-width:5rem;padding:.42rem;text-align:right;border-bottom:1px solid #e1e6e1}
th:first-child,td:last-child{text-align:left}thead{background:#e5efe7}div{overflow:auto}summary{color:#155d50;font-weight:600;cursor:pointer;padding:.45rem 0}
small{overflow-wrap:anywhere}.letters{font-size:1.45em;border-radius:9px;background:#e4efe5;padding:.45em .8em;margin:.3em 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(270px,100%),1fr));gap:12px}
article{padding:14px 16px;border-radius:12px;background:#edf4ee;border-left:4px solid #71a692}
article a{font-weight:700;margin:0 8px 0 0}article small{color:#3a5e53;line-height:1.3;display:block;margin-top:6px}
.bars{margin:-5px 0 9px}.bars i{display:block;height:7px;background:#08745f;border-radius:3px}.bars i+i{background:#9f693b;margin-top:3px}nav{display:flex;gap:8px;flex-wrap:wrap;margin:1em 0}nav a{border:1px solid #618b80;padding:4px 9px;margin:0;border-radius:7px}
section{scroll-margin:12px}a:hover{color:#cc732e}#comparisons th{min-width:100px}#comparisons th:first-child{min-width:210px}
</style></head><body><main id="top"><header><b>PICTOGLYPH &nbsp; / &nbsp; P67–P74</b><h1>What can the signs tell us?</h1>""",
            f'<p>{scope} · {progress["completed"]}/{progress["planned"]} runs verified · {progress["blocked_rows"]} unsupported metric rows · {progress["unpaired_rows"]} unmatched · Reserved tests excluded</p>']
    page.append('<nav>' + ''.join(f'<a href="#{p}">{p}</a>' for p in plan["phases"]) + '<a href="#comparisons">All comparisons</a></nav>')
    if not standalone:
        page.append('<a href="highlights.csv">Highlights</a><a href="summary.csv">Comparisons</a><a href="arms.csv">By sample</a><a href="progress.json">Progress</a><a href="plan.json">Sources</a>')
        page.append('<a href="candidates.csv">Candidates</a><a href="extensions.csv">Longer forms</a>')
    page.append('</header>' + opening(summaries))
    blocked = sorted({(a["phase"], a["arm"], r["dataset"], r.get("reason","")) for a in results.values()
                      for r in a["rows"] if r.get("status") == "BLOCKED_DATA"})
    if blocked:
        page.append('<section><h2>Where the sample was too small</h2>')
        for phase, arm, name, reason in blocked:
            page.append(f'<p>{escape(phase)} · {escape(arm)} · {escape(name)}<br>{escape(reason)}</p>')
        page.append('</section>')
    page.append('<section id="comparisons"><h2>Matched comparisons</h2><p>Selected averages three overlapping quarter samples. Full uses all eligible training groups. Each row has the same validation cases for both sizes. Gain compares each method with its control at the same size. Multiply a change in accuracy or coverage by 100 for percentage points. Average precision measures how well positives rank. Pair AUC is 0.5 at chance. The exact arithmetic check stays fixed across samples. Verified fraction is the share of all eligible checks with both a recurring training marker and matching arithmetic.</p>')
    page.append('<details><summary>Show all paired results</summary><div><table><thead><tr><th>Study</th><th>N</th><th>Selected</th><th>Gain</th><th>Full</th><th>Control</th><th>Gain</th><th>Measure</th></tr></thead><tbody>')
    for r in focus(summaries):
        page.append(f'<tr><th><a href="#{r["phase"]}">{r["phase"]}</a><br>{escape(r["dataset"])}<br><small>{escape(r["method"])} vs {escape(r["control"])}</small></th><td>{r["n"]:,}</td>')
        for k in ("selected_mean", "selected_gain", "full", "full_control", "full_gain"):
            css = "loss" if r[k] < 0 else "COMPLETE"
            shown = format(r[k], "+.4f" if "gain" in k else ".4f")
            page.append(f'<td class="{css}">{shown}</td>')
        page.append(f'<td>{escape(r["metric"].replace("_"," "))}</td></tr>')
    page.append('</tbody></table></div></details><p>Top-1 gives credit for the first choice. Compare methods within a row. A blocked selected run prevents a paired comparison. The full score remains visible below when available. Small changes need replication.</p></section>')
    for phase in plan["phases"]:
        page.append(f'<section id="{phase}"><small>{phase} &nbsp; · &nbsp; <a href="#top">Top</a></small><h2>{PHASES[phase]}</h2><p>{NOTES[phase]}</p>')
        for code, arm, dataset, audit, _ in audits:
            if code == phase and arm == "full":
                page.append(_details(code, dataset, audit))
        page.append(_leads(phase, leads))
        panels = defaultdict(lambda: defaultdict(list))
        for row in summaries:
            if row["phase"] == phase:
                panels[row["dataset"]][row["metric"]].append(row)
        for name, metrics in panels.items():
            page.append(f'<h3>{escape(name)}</h3>')
            for key, rows in metrics.items():
                page.append(f'<details><summary>{escape(key)} · Δ is full minus selected</summary>{_table(rows)}</details>')
        if not standalone:
            for arm in plan["arms"]:
                folder = f"{phase}-{arm}"
                if folder not in results:
                    continue
                links = [f'<a href="{folder}/{quote(name)}">{escape(name)}</a>' for name in sorted(results[folder]["checksums"])]
                page.append(f'<small>{escape(arm)} · {" ".join(links)}</small><br>')
        page.append('</section>')
    page.append('<section><h2>Sources and limits</h2><p>Local noncommercial development. Catalogue boundaries, sign IDs and amounts reflect editorial decisions. Prior inspection of HT 88 and HT 122 informed the design. Reusing the development objects makes these exploratory tests. They cannot establish a translation.</p>')
    for name, item in plan.get("sources", {}).items():
        if isinstance(item, dict) and "credit" in item:
            page.append(f'<p><b>{escape(name)}</b> · {escape(item["credit"])}</p>')
    page.append('</section>')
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
    audits = list(records(output, results))
    html = _html(output, plan, progress, summaries, results, audits=audits)
    _atomic(output / "extensions.csv", _csv(EXTENSIONS, extensions(audits)))
    _atomic(output / "candidates.csv", _csv(LEDGER, ledger(audits)))
    _atomic(output / "arms.csv", _csv([*ARM, *extras], arms))
    _atomic(output / "highlights.csv", _csv(COLUMNS, focus(summaries)))
    _atomic(output / "summary.csv", _csv(SUMMARY, summaries))
    _atomic(output / "index.html", html)
    _atomic(output / "progress.json", json.dumps(progress, indent=2, allow_nan=False) + "\n")
