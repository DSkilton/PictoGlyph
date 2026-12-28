"""Verified, matched results and a self-contained graph explorer."""
import json
from html import escape
from urllib.parse import quote

from ..pg_context_learning.report import ARM, SUMMARY, _atomic, _csv, _summarise, _table
from ..pg_extended_research.common import sha
from ..pg_semantic_discovery.report import COLUMNS
from ..pg_hypothesis_research.report import focus
from . import graph, view
from .study import PHASES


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
    net, _, _ = graph.build(output, results, sha(output / "plan.json"))
    progress.update(graph_nodes=len(net["nodes"]), graph_edges=len(net["edges"]))
    progress["independent_replication"] = "BLOCKED_DATA"
    page = view.render(output, results, plan, progress, highlights, summary)
    for phase in plan["phases"]:
        title = PHASES[phase]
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
    _atomic(output / "evidence-graph.json", json.dumps(net, ensure_ascii=False, allow_nan=False))
    _atomic(output / "index.html", page)
    _atomic(output / "progress.json", json.dumps(progress, indent=2, allow_nan=False)+"\n")
