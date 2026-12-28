"""Read the equations first, then follow any tablet into the offline evidence graph."""
import json
import re
from fractions import Fraction
from html import escape

from ..pg_hypothesis_research.view import HEAD, EXPLORER, SCRIPT
from .graph import FOLLOWUP

STYLE = """
#ledger td,#blind td{white-space:nowrap;font-variant-numeric:tabular-nums}
#ledger button{padding:4px 10px;color:var(--green);font-weight:650}
#ledger button:hover{color:white}
#ledger td:last-child{white-space:normal;min-width:140px}
#ledger tr.extra td{background:#f5f3eb}
.nums{display:flex;flex-wrap:wrap;margin:16px 0;gap:1px;background:var(--line);border-radius:8px;overflow:hidden}
.nums div{flex:1;min-width:144px;padding:12px 16px;background:var(--light)}
.nums strong{display:block;font:normal 2rem/1.3 Georgia,serif}
@media(max-width:560px){.nums div{min-width:45%;padding:9px}.nums strong{font-size:1.6rem}
#ledger th,#ledger td{padding:7px 4px;font-size:.8rem}#ledger td:last-child{min-width:110px}
#ledger button{padding:5px}#ledger th{white-space:normal}nav{gap:10px}
#ledger .scroll{max-height:none}#ledger table,#ledger thead,#ledger tbody{display:block}
#ledger tr{display:grid;grid-template-columns:1.1fr 1fr .9fr 1.2fr .9fr;align-items:center}
#ledger td{border:none}#ledger th:last-child{display:none}
#ledger td:last-child{grid-column:1/-1;border-bottom:1px solid var(--line);padding-top:0}
#ledger tr.extra{background:#f5f3eb}}
"""
LINKS = """
for(const b of document.querySelectorAll("[data-parent]")) b.onclick=()=>{
 el("arm").value="full";el("phase").value="";el("search").value=b.dataset.parent;
 update();
 const entry=data.cases.find(x=>x.arm==="full"&&x.claim_id===current&&x.groups.includes(b.dataset.parent));
 if(entry){parentKey=b.dataset.parent;partition=entry.split;draw()}
 el("graph").scrollIntoView()
};
"""


def _qty(value):
    if value is None:
        return "—"
    q = Fraction(value)
    n, part = divmod(abs(q), 1)
    symbol = {Fraction(1, 4): "¼", Fraction(1, 2): "½", Fraction(3, 4): "¾"}
    text = f"{n or ''}{symbol[part]}" if part in symbol else str(abs(q))
    return ("−" if q < 0 else "") + text


def _order(item):
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", item["document"]))


def _ledger(details):
    first = details.get("P83", {})
    rows = first.get("validation", [])
    if not rows:
        return ""
    original = [x for x in rows if x["original"]]
    matched = sum(x["scores"]["strict"]["exact"] for x in original)
    trained = sum(x["scores"]["trained"]["exact"] for x in original)
    expanded = sum(x["scores"]["trained"]["exact"] for x in rows)
    improved = sum(x["scores"]["trained"]["closeness"] > x["scores"]["strict"]["closeness"] for x in original)
    side = {(x["document"], x["row"]): x for x in details["P84"].get("validation", []) if x["side"]}
    cards = [(f"{matched}/{len(original)}", "Original rule"), (f"{trained}/{len(original)}", "Fitted rule, same lists"),
             (str(improved), "Original sums closer"), (f"{expanded}/{len(rows)}", "Expanded sample")]
    parts = ['<section id="ledger"><div class="eyebrow">P83 and P84 · Full training</div>',
             '<h2>Which KU-RO lists add up?</h2><div class="nums">']
    parts.extend(f'<div><strong>{v}</strong>{label}</div>' for v, label in cards)
    labels = dict(uncertain="widest boundary", wider="wider boundary", strict="original boundary", divider="single divider")
    parts.append(f'</div><p>The training tablets selected the <b>{labels[first["fit"]["rule"]]}</b> rule. '
                 'Gap is recorded minus fitted. A positive gap means the fitted sum is short. '
                 'Select a tablet to inspect the evidence for both faces.</p>')
    parts.append('<div class="scroll"><table><thead><tr><th>Tablet<th>Original<th>Fitted<th>Recorded<th>Gap<th>Check</tr></thead><tbody>')
    for x in sorted(rows, key=lambda row: (not row["original"], _order(row))):
        base, fit = x["scores"]["strict"], x["scores"]["trained"]
        mark = "Balances" if fit["exact"] else "Unresolved"
        if not x["original"]:
            mark = "New list · " + mark.lower()
        elif fit["closeness"] > base["closeness"]:
            mark = "Now balances" if fit["exact"] else "Closer"
        key = (x["document"], x["row"])
        if key in side:
            mark += " · separate column tested below"
        tone = "supports" if fit["exact"] else "challenges"
        kind = "" if x["original"] else "extra"
        name = escape(x["group"])
        parts.append(f'<tr class="{kind}"><td><button data-parent="{name}">{escape(x["document"])}</button></td>'
                     f'<td>{_qty(base["expected"])}</td><td>{_qty(fit["expected"])}</td><td>{_qty(x["observed"])}</td>'
                     f'<td>{_qty(fit["gap"])}</td><td class="{tone}">{mark}</td></tr>')
    parts.append('</tbody></table></div><p class="minor">Shaded rows enter only the expanded comparison. '
                 'The widest rule admits quantities beside a damaged compound label. A missing amount still breaks the list. '
                 'Different qualifiers may refer to different units.</p>')
    for x in side.values():
        s = x["side"]
        ctrl = s["control"]
        main = x["scores"]["separated"]
        text = f'{ctrl["matches"]} of {ctrl["subsets"]} same-size subsets also match the side amount.' if "matches" in ctrl else ""
        parts.append(f'<aside><b>{escape(x["document"])} · {escape(s["marker"])}</b> &nbsp; '
                     f'{" + ".join(map(_qty,s["terms"]))} = {_qty(s["score"]["expected"])} '
                     f'against {_qty(s["recorded"])} recorded. {text} '
                     f'The remaining sum is {_qty(main["expected"])} against {_qty(x["observed"])} recorded.</aside>')
    parts.append('</section>')
    return "".join(parts)


def _findings(details):
    result = []
    for x in details["P85"].get("divider", {}).get("validation", []):
        fit = details["P85"]["divider"]["fit"]
        result.append(("P85 · " + x["document"], f'Allowing one divider, {x["compatible"]} of {details["P85"]["assignments"]:,} '
                       f'fraction assignments balance. {x["compatible_retained"]} of {fit["retained"]} balance after fitting the training equations.'))
    if details["P86"]:
        d = details["P86"]["component"]["diagnostics"]
        if "balanced" in d:
            pos, neg = d["balanced"], d["unbalanced"]
            result.append(("P86 · Hidden entries", f'Arithmetic restores {pos["hits"]["arithmetic"]:g}/{pos["n"]} masked amounts '
                           f'in balanced lists and {neg["hits"]["arithmetic"]:g}/{neg["n"]} in the rest. Masks on the same list share one equation.'))
    for x in details["P87"].get("validation", []):
        if x["same_face"]:
            continue
        totals = (x["terms"][0], x["terms"][-1])
        checks = [f'{_qty(c["expected"])} vs {_qty(v)}' if c else 'unknown' for c, v in zip(x["components"], totals)]
        result.append(("P87 · " + x["group"].split(":")[-1], f'{" + ".join(map(_qty,x["terms"]))} = {_qty(x["expected"])} '
                       f'against {_qty(x["observed"])} recorded. The two component checks give {" and ".join(checks)}. '
                       'A matching grand total alone cannot restore missing entries.'))
    if "voting_tablets" in details["P88"]:
        x = details["P88"]
        result.append(("P88 · Hand attribution", f'{x["voting_tablets"]} of {x["held_tablets"]} tablets with KU-RO checks '
                       'had a hand supported on at least two training tablets at that site.'))
    if details["P89"]:
        x = details["P89"]
        result.append(("P89 · Item markers", f'The threshold of ten uses {len(x["validation"])} entries from {x["held_tablets"]} '
                       f'tablets. {x.get("changed_forecasts",0)} of {x["draws"]} training shuffles changed at least one forecast.'))
    if not result:
        return ""
    return ('<section><div class="eyebrow">P85 to P89 · Full training</div><h2>What else can we check?</h2>' +
            ''.join(f'<p><b>{escape(title)}</b> &nbsp; {escape(text)}</p>' for title, text in result) + '</section>')


def _blind(runs):
    if not any(r["blind"] for r in runs.values()):
        return ""
    page = ['<section id="blind"><div class="eyebrow">P90 · Sign names hidden during selection</div>',
            '<h2>Which markers passed the blind search?</h2><p>A candidate needs exact sums on two distinct training tablets. '
            'Its name is revealed after ranking. The last column counts exact sums among the validation rows it flagged.</p>'
            '<div class="scroll"><table><thead><tr><th>Training<th>Rule<th>IDs searched<th>Candidate<th>Best tablet count<th>Exact / flagged</tr></thead><tbody>']
    for arm, group in runs.items():
        for name in ("strict", "broad"):
            item = group[name]
            if not item:
                continue
            stats = group["blind"]["max_support"][name]
            label = ", ".join(item["recurrent"]) or "Abstained"
            hits = f'{item["verified"]}/{item["triggered"]}' if item["triggered"] else "—"
            page.append(f'<tr><td>{escape(arm)}<td>{name}<td>{len(item["candidates"])}<td>{escape(label)}'
                        f'<td>{stats["observed"]}<td>{hits}</tr>')
    page.append('</tbody></table></div>')
    full = runs["full"]["blind"]
    if full:
        for rule, score in full["max_support"].items():
            page.append(f'<p><b>{rule.capitalize()} · </b>In {score["at_least"]} of {score["draws"]} training shuffles, '
                        f'at least one marker reached {score["observed"]} or more matching tablets.</p>')
            for candidate in runs["full"][rule]["candidates"]:
                if candidate["recurrent"]:
                    parents = [n.split(":")[-1] for n in candidate["training_exact_parents"]]
                    varied = len(candidate["varied_exact_parents"])
                    page.append(f'<p class="minor">ID {candidate["opaque_id"]} · {escape(candidate["marker"])} · '
                                f'{escape(", ".join(parents))}. {varied} of {len(parents)} training tablets still match '
                                'if lists with identical entries are removed.</p>')
    page.append('<p class="minor">The strict rule keeps matching qualifiers. The broad rule allows different qualifiers and internal dividers. '
                'The shuffle repeats the search within one rule. It does not adjust for earlier exploration or all five rule families. '
                'Below, P90 scores use all eligible positions, including abstentions, and weight tablets equally.</p></section>')
    return "".join(page)


def render(plan, progress, highlights, claims, cases, net, details):
    header = HEAD.replace("P75–P82", "P83–P90").replace("Evidence for sign hypotheses", "Linear A accounts").replace("</style>", STYLE+"</style>")
    nav, graph = EXPLORER.replace("m058", "HT 118").split("</nav>")
    if details["P90"]["full"]["blind"]:
        nav = nav.replace('<nav>', '<nav><a href="#blind">Blind search</a>')
    mode = "CPU replay" if plan["public_only"] else "GPU queue"
    page = [header, f'{mode} · {progress["completed"]} of {progress["planned"]} runs verified · '
            f'{progress["graph_nodes"]:,} nodes · {progress["graph_edges"]:,} links</div></header><main>',
            nav+"</nav>", _ledger(details), _blind(details["P90"]), _findings(details), graph]
    meta = {n["label"]:{} for n in net["nodes"] if n["type"]=="object"}
    by_id = {n["id"]:n for n in net["nodes"]}
    for edge in net["edges"]:
        target = by_id[edge["target"]]
        if target["type"] == "metadata":
            meta[by_id[edge["source"]]["label"]][target["field"]] = target["label"]
    raw = json.dumps(dict(claims=claims, cases=cases, next=FOLLOWUP, meta=meta),
                     allow_nan=False, ensure_ascii=False, separators=(",",":"))
    page.append('<script type="application/json" id="payload">'+raw.replace("<","\\u003c")+'</script><script>' + SCRIPT + LINKS + '</script>')
    page.append("""<section id="scores"><div class="eyebrow">Paired development runs</div>
<h2>Selected and full training</h2>
<p>Selected averages the 17, 42 and 73 samples. Full uses all eligible training groups. Both use the same validation panel. Higher scores are better. Gains subtract each run’s control on the original scale.</p>
<aside>Each experiment has a different question. The studies test arithmetic functions. No match establishes a translation. Reusing these objects makes the comparisons exploratory. The graph records alternative explanations and shared witnesses. Its assessment labels describe the observations and carry no calibrated probability.</aside>
<div class="scroll"><table><thead><tr><th>Study<th>Dataset<th>Score<th>N<th>Method<th>Control<th>Selected<th>Full<th>Full control<th>Full gain</tr></thead><tbody>""")
    for row in highlights:
        cells = [str(row[k]) for k in ("phase","dataset","metric","n","method","control")]
        cells.extend(format(row[k], ".4f") for k in ("selected_mean","full","full_control"))
        cells.append(format(row["full_gain"],"+.4f"))
        page.append("<tr>"+"".join("<td>"+escape(value)+"</td>" for value in cells)+"</tr>")
    page.append(f'</tbody></table></div><p>{progress["blocked_rows"]} blocked and {progress["unpaired_rows"]} unpaired metric rows. '
                'Open the audit for partial results. N counts checks, cases, objects or pairs according to the task.</p>')
    page.append("""<p class="minor">Closeness is the smaller amount divided by the larger. Missing predictions receive zero.
    The fraction score measures the share of assignments that balance. One minus Brier rewards accurate probability forecasts.
    Blocked rows flag insufficient data. Tablets can contribute to several studies and both faces count as one object.</p>""")
    page.append('</section><section id="audit"><h2>Scores, controls and audit</h2><p>Δ is full minus the selected mean. SD measures variation across overlapping training samples.</p>')
    return "".join(page)
