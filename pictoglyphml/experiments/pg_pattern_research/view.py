"""Small offline report with a print layout and no external assets."""
from html import escape

from . import graph

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f2;color:#193531;font:16px/1.55 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:30px 22px 70px}header{padding:34px 38px;background:#103936;color:#fff;border-radius:18px}
header p{color:#d6ede8;margin-bottom:0}header small{color:#9ee9d3;font-weight:700;letter-spacing:.14em}
h1,h2,h3{line-height:1.18;letter-spacing:-.035em}h1{font-size:clamp(32px,5vw,52px);margin:14px 0}h2{margin:32px 0 8px}
p{max-width:82ch}section{padding:2px 0}article,details{border-radius:13px;border:1px solid #d0dfd9;background:white;padding:20px;margin:12px 0}
article{border-left:5px solid #288574}a{color:#006655}summary{font-weight:680;cursor:pointer}div{overflow:auto}
table{border-collapse:collapse;min-width:100%;white-space:nowrap;font:14px/1.45 system-ui;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:10px;border-bottom:1px solid #dce5e1}th:first-child{text-align:left}thead th{background:#dcebe5;font-weight:600}
tr:hover{background:#edf6f3}td.fail,.BLOCKED_DATA{color:#954112}td.gain{color:#006656}small,.minor{font-size:14px;color:#4e6663}
.minor{overflow-wrap:anywhere}.bars{display:grid;grid-template-columns:170px repeat(2,1fr);gap:10px;align-items:center}
.bar{background:#eaf0ed;border-radius:5px;display:flex;align-items:center;padding-right:5px;justify-content:space-between;gap:3px}
.bar i{height:24px;background:#177b6d;border-radius:5px} .bar:nth-child(3n) i{background:#6e69ad}
.bar b{font:600 14px system-ui}article p:last-child{margin-bottom:0}
@media(max-width:620px){header,article,details{padding:14px}main{padding:12px}.bars{grid-template-columns:90px 1fr 1fr;font-size:13px;gap:6px}.bar b{font-size:12px}th,td{padding:7px}}
@media print{main{padding:0}body,header{background:white;color:black}header p,header small{color:#354745}table{white-space:normal;font-size:11px}tr,article{break-inside:avoid}details{display:none}}
"""


def memory(summary, audit):
    values = {(r["dataset"].split("-")[-1],r["method"]): r["full"] for r in summary
              if r["phase"]=="P97" and r["metric"]=="equal_parent_top1" and r["status"]=="COMPLETE"}
    if len(values)!=12:
        return ""
    labels = dict(frozen_parent="Frozen parent",fresh="Fresh",retrieval="Fresh + retrieval",checkpoint="Adapted",
                  both="Adapted + retrieval",pooled="Pooled")
    page = '<h2>What does the model retain?</h2><p>Full training · masked sign accuracy with one vote per parent. The first batch comes from Haghia Triada, the second from other recorded sites. This is a simulated order of learning.</p>'
    page += '<article><div class="bars"><b>Model</b><b>First site</b><b>Other sites</b>'
    ceiling = max(values.values()) or 1
    for key,label in labels.items():
        page += f'<span>{label}</span>'
        for side in ("old","new"):
            val = values[side,key]
            page += f'<div class="bar"><i style="width:{70*val/ceiling:.1f}%"></i><b>{val:.2%}</b></div>'
    page += '</div><p class="minor">Bars use the same scale in both columns. Retrieval uses earlier training examples only. Pooled fitting mixes both batches from the start.</p>'
    for side,title,contrast in [("old","Adaptation vs frozen on the first site","checkpoint_minus_frozen_parent"),
                                ("old","Adding retrieval after adaptation on the first site","both_minus_checkpoint"),
                                ("new","Adaptation with retrieval vs fresh on other sites","both_minus_fresh")]:
        c = audit["panels"][side]["contrasts"][contrast]
        if c["interval"]:
            lo,hi = c["interval"]
            page += f'<p>{title} <b>{c["delta"]*100:+.2f} pp</b> (95% parent bootstrap interval {lo*100:+.2f} to {hi*100:+.2f}).</p>'
    return page+'</article>'


def render(output, results, plan, progress, highlights, summary):
    audit = graph.candidates(output, results)
    title = "P91 + P98" if len(plan["phases"])==2 else "P91–P98"
    tag = "CPU" if plan["public_only"] else "GPU queue"
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PictoGlyph · {title}</title><style>{STYLE}</style><body><main><header>
<small>PICTOGLYPH &nbsp; / &nbsp; {title} &nbsp; / &nbsp; {tag}</small>
<h1>Patterns in Linear A</h1><p>{progress["completed"]} of {progress["planned"]} development runs verified · Three selected training samples and one full fit · Reserved tests sealed</p></header><section>
<article><b>Independent replication awaits new objects.</b> P98 checks opportunities on the same development material as P91. Repeated editions and selected samples do not add independent witnesses. The catalogue labels below were revealed after ranking.</article>'''
    if audit:
        page += f'''<h2>Which sequences recurred?</h2>
<p>The full search saw {audit["searched"]:,} distinct training sequences of two to five signs. It froze {len(audit["patterns"])} candidates.
At least one recurred on <b>{audit["hit_parents"]} of {audit["n"]} development objects</b>, against a mean of {audit["expected_parents"]:.2f} after shuffling within intact runs.</p>'''
        if "opportunity_parents" in audit:
            page += f'<p>Only {audit["opportunity_parents"]} objects contained all the signs for at least one candidate within a single run, in any order. These opportunities describe coverage. The comparison still includes all {audit["n"]} objects.</p>'
        page += '<p class="minor">Rank is by training excess within length. The samples column counts how many selected shortlists also include the pattern. Each p value uses the strongest excess in each shuffle. The validation comparison covers the frozen list. These scores test order, not meaning.</p>'
        page += '<div><table><thead><tr><th>Catalogue label<th>IDs<th>Rank<th>Samples<th>Train<th>Train p<th>Possible<th>Observed<th>Shuffle mean<th>Validation p</tr></thead><tbody>'
        for row in sorted(audit["patterns"],key=lambda x:(len(x["signs"]),x["rank"])):
            page += f"""<tr><th>{escape(row['catalogue'])}<td>{escape(' · '.join(row['signs']))}<td>{row['rank']}<td>{row['selected']}/{row['samples']}
<td>{row['train']}<td>{row['p_max']:.3f}<td>{row.get('opportunities','—')}<td>{row['validation']}<td>{row['validation_expected']:.2f}<td>{row['validation_p_max']:.3f}</tr>"""
        page += '</tbody></table></div>'
    page += ledger(graph.load(output,results,"P95"))
    page += memory(summary,graph.load(output,results,"P97"))
    if highlights:
        page += '<h2>Paired comparisons</h2><p>Each row keeps the same evaluation objects across training samples. Differences use the original score scale. A negative difference favours the control.</p>'
        page += '<div><table><thead><tr><th>Study and panel<th>Measure<th>N<th>Method<th>Control<th>Selected<th>Full<th>Full control<th>Difference</tr></thead><tbody>'
        for r in highlights:
            name = escape(r["dataset"].removeprefix("linear-a-"))
            page += f'<tr><th>{r["phase"]} · {name}</th>'
            for key in ("metric","n","method","control"):
                page += '<td>'+escape(str(r[key]).replace('_',' '))+'</td>'
            page += ''.join(f'<td>{r[k]:.4f}</td>' for k in ("selected_mean","full","full_control"))
            cls = 'gain' if r["full_gain"]>0 else 'fail'
            page += f'<td class="{cls}">{r["full_gain"]:+.4f}</td></tr>'
        page += '</tbody></table></div>'
    return page + '<h2>Study details</h2><p class="minor">SD measures variation across the three selected fits. Δ is full minus selected mean. Expand a row for controls and sample sizes.</p>'


def ledger(audit):
    if not audit:
        return ""
    rules = [r for r in audit["validation_search"] if "marker" in r]
    hit, base = audit["nominated"], audit["position_only"]
    page = f'''<h2>Do the amounts agree?</h2><p>Across {hit["parents"]} eligible development objects, the marker rules made a prediction on {hit["covered"]} and matched at least once on <b>{hit["verified"]}</b>. Position and list length alone covered {base["covered"]} and matched on <b>{base["verified"]}</b>. One matching row is enough to count an object. Inspect the misses too.</p>
<div><table><thead><tr><th>Marker<th>Rule<th>Possible<th>Matched<th>Shuffle mean<th>Adjusted p</tr></thead><tbody>'''
    for r in sorted(rules,key=lambda row:-row["opportunities"]):
        page += f"""<tr><th>{escape(r["marker"])}<td>{escape(r["rule"])}<td>{r["opportunities"]}<td>{r["hits"]}<td>{r["expected"]:.2f}<td>{r["p_max"]:.3f}</tr>"""
    page += '</tbody></table></div><details><summary>Inspect the individual amounts, including misses</summary><div><table><thead><tr><th>Marker<th>Record<th>Rule<th>Inputs<th>Expected<th>Recorded<th>Difference</tr></thead><tbody>'
    for r in audit["validation"]:
        if not r["nominated"]:
            continue
        pred = r["predictions"].get(r["nominated"],{})
        record = f'{r["document"]} · {r["row"]}'
        fields = [record,r["nominated"],", ".join(r["inputs"]),pred.get("expected","—"),r["observed"],pred.get("difference","—")]
        page += '<tr><th>'+escape(r["marker"])+'</th>'+''.join('<td>'+escape(str(v)) for v in fields)+'</tr>'
    return page+'</tbody></table></div><p>Difference is recorded amount minus predicted amount. A dash means the rule lacked the required inputs. Catalogue numbers refer to the normalised transcription.</p></details>'
