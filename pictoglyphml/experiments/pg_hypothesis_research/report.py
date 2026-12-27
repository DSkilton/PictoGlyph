"""Verified, matched results and a self-contained graph explorer."""
import json
from html import escape
from urllib.parse import quote

from ..pg_context_learning.report import ARM, SUMMARY, _atomic, _csv, _summarise, _table
from ..pg_extended_research.common import sha
from ..pg_semantic_discovery.report import COLUMNS
from . import graph, view
from .study import PHASES

CLAIM = ("id","phase","arm","corpus","subject","claim","confidence","validation_objects",*graph.RELATIONS,"mixed")
OBS = ("id","claim_id","phase","arm","corpus","subject","claim","split","groups","relation","detail","alternative","source","index")


def focus(summaries, arms):
    controls = {}
    for r in arms:
        key = r["phase"], r["dataset"], r["metric"], r["method"]
        if controls.setdefault(key, r.get("control")) != r.get("control"):
            raise ValueError("Control changed across arms")
    rows = {(r["phase"], r["dataset"], r["metric"], r["method"]):r for r in summaries if r["status"]=="COMPLETE"}
    for key, a in rows.items():
        baseline = controls.get(key)
        if not baseline:
            continue
        b = rows.get((*key[:3], baseline))
        if not b or (a["n"], a["eval_sha256"]) != (b["n"], b["eval_sha256"]):
            continue
        yield dict(phase=key[0], dataset=key[1], metric=key[2], method=key[3], n=a["n"], control=baseline,
                   selected_mean=a["selected_mean"], selected_control=b["selected_mean"],
                   selected_gain=a["selected_mean"]-b["selected_mean"], full=a["full"], full_control=b["full"],
                   full_gain=a["full"]-b["full"], full_minus_selected=a["full"]-a["selected_mean"])


def diagnostics(output, results):
    for folder, item in sorted(results.items()):
        if item["arm"] != "full":
            continue
        for filename in sorted(item["checksums"]):
            if not filename.endswith(".json") or filename=="witnesses.json":
                continue
            entry = json.loads((output / folder / filename).read_bytes())
            if filename=="p79-indus-terminals.json" and entry.get("exact_target_blocks"):
                exact = entry["exact_target_blocks"]
                yield (f"P79 · P122–P385 on {exact['observed']} objects versus {exact['expected']:.2f} expected "
                       f"after matching lengths and endpoints. The unadjusted single-pair upper tail is "
                       f"{exact['single_pair_tail']:.4f}. Earlier inspection of these same objects suggested the pair.")
            if filename.startswith("p81-") and "fit" in entry:
                low, high = entry["paired_equal_parent"]["base"]["interval95"]
                yield (f"P81 · {filename[4:-5]} selected {', '.join(entry['fit']['selected']) or 'no extra fields'}. "
                       f"Equal-object gain over the base, 95% bootstrap interval {100*low:+.2f} to {100*high:+.2f} pp.")
            if filename.startswith("p82-") and "comparison_coverage" in entry:
                yield f"P82 · {entry['dataset']} has {entry['comparison_coverage']:.1%} comparison coverage."


def write(output, plan, results, standalone=False):
    planned = {f"{phase}-{arm}" for phase in plan["phases"] for arm in plan["arms"]}
    if results.keys()-planned:
        raise ValueError("Unknown arm")
    arms, summary = _summarise(plan, results)
    progress = dict(status="COMPLETED_DEVELOPMENT" if len(planned)==len(results) else "IN_PROGRESS",
                    planned=len(planned), completed=len(results), pending=sorted(planned-results.keys()),
                    workers={key:r.get("worker") for key,r in results.items()},
                    blocked_rows=sum(r["status"]=="BLOCKED_DATA" for r in summary),
                    unpaired_rows=sum(r["status"]=="UNPAIRED" for r in summary), reserved_test_evaluated=False)
    highlights = list(focus(summary, arms))
    net, claims, cases = graph.build(output, results, sha(output / "plan.json"))
    progress.update(graph_nodes=len(net["nodes"]), graph_edges=len(net["edges"]))
    page = view.render(plan, progress, highlights, claims, cases, net, list(diagnostics(output,results)))
    for phase, title in PHASES.items():
        page += f'<details><summary>{phase} · {escape(title)}</summary>'
        rows = [r for r in summary if r["phase"]==phase]
        for dataset, metric in sorted({(r["dataset"], r["metric"]) for r in rows}):
            page += f'<h3>{escape(dataset)} · {escape(metric)}</h3>'
            page += _table([r for r in rows if r["dataset"]==dataset and r["metric"]==metric])
        if not rows:
            page += '<p>Waiting for results</p>'
        if not standalone:
            for name, record in sorted(results.items()):
                if record["phase"] == phase:
                    links = [f'<a href="{name}/{quote(f)}">{escape(f)}</a>' for f in sorted(record["checksums"])]
                    page += f'<p class="minor">{name} · ' + ' &nbsp; '.join(links) + '</p>'
        page += '</details>'
    page += '<h2>Development sources</h2>'
    for key, source in plan.get("sources",{}).items():
        if isinstance(source,dict):
            page += f'<p class="minor"><b>{escape(key)}</b> · {escape(source["credit"])}</p>'
    page += '</section></main></body></html>'
    if standalone:
        return page
    extra = sorted({k for r in arms for k in r} - set(ARM))
    _atomic(output / "arms.csv", _csv([*ARM,*extra], arms))
    _atomic(output / "summary.csv", _csv(SUMMARY, summary))
    _atomic(output / "highlights.csv", _csv(COLUMNS, highlights))
    _atomic(output / "hypotheses.csv", _csv(CLAIM, claims))
    _atomic(output / "observations.csv", _csv(OBS,[dict(r, groups=" | ".join(r["groups"])) for r in cases]))
    _atomic(output / "evidence-graph.json", json.dumps(net, ensure_ascii=False, allow_nan=False))
    _atomic(output / "index.html", page)
    _atomic(output / "progress.json", json.dumps(progress, indent=2, allow_nan=False)+"\n")
