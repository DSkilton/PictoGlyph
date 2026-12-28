"""A self-contained, searchable review of discovery tests and controls."""
from html import escape
from statistics import fmean
import json

from ..pg_pattern_research.view import STYLE
from . import audit, evidence

EXTRA = """
nav{display:flex;gap:9px;flex-wrap:wrap;margin-top:18px}nav a{padding:5px 11px;border:1px solid #658b85;color:#e4f7ed;text-decoration:none;border-radius:8px;font-size:14px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;margin-top:20px;border-radius:10px;background:#385a54}
.stats span{background:#1e4c46;padding:13px 17px;font-size:14px;color:#ceebe4}.stats b{display:block;color:white;font-size:24px}
input,select,button{font:inherit;color:#193531;padding:9px 12px;border-radius:7px;background:white;border:1px solid #8ea9a3}
input{min-width:0;flex:1}button{cursor:pointer}.filters{display:flex;gap:8px;flex-wrap:wrap;padding:4px 0}
.mark{font-weight:700;background:#ddf1e7;color:#115946;border-radius:6px;padding:3px 7px}
.match{padding:13px 16px;margin:7px 0}.match summary{font-size:16px}.match summary small{font-weight:400;float:right;margin-left:8px}
.match p{overflow-wrap:anywhere}.match[open]{border-color:#619c8f}.match[open] summary{border-bottom:1px solid #dae5e1;padding-bottom:10px}
.plus{color:#006656}.minus{color:#98441f}.bottom{margin-top:22px}.guide{margin-top:10px;font-size:15px}
@media(max-width:690px){.stats{grid-template-columns:repeat(2,1fr)}.match summary small{float:none;display:block;margin:5px 0 0 17px}
input{flex-basis:100%}nav a{font-size:13px}.stats span{padding:9px}.stats b{font-size:21px}}
"""
FILTER = r"""<script>
const list=Array.from(document.querySelectorAll('.match')), field=document.getElementById('find'), script=document.getElementById('script');
function change(){
    const words=field.value.toLowerCase().split(/\s+/);
    let found=0;
    for(const row of list){
        row.hidden=!!((script.value&&row.dataset.name!==script.value)||words.some(t=>!row.textContent.toLowerCase().includes(t)));
        if(!row.hidden)found++;
    }
    document.getElementById('count').textContent=found+' of '+list.length+' candidates';
}
field.oninput=script.onchange=change;
document.getElementById('clear').onclick=()=>{field.value=script.value='';change();field.focus()};
change();
</script>"""


def table(headings, rows):
    title = "".join(f"<th>{escape(h)}</th>" for h in headings)
    body = "".join("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in row)+"</tr>" for row in rows)
    return f"<div><table><thead><tr>{title}</tr></thead><tbody>{body}</tbody></table></div>"


def _coverage(info):
    rows = [(evidence.label(k), r["train"], r["validation"], r["signs"], f'{r["occurrences"]:,}',
             r.get("site", 0), r.get("period", 0)) for k, r in info["panels"].items()]
    page = '<details id="inventory"><summary>Graph connectivity and source coverage</summary>'
    page += f'<p>The reference graph has {info["nodes"]:,} nodes in {info["components"]:,} weakly connected components. '
    page += f'The largest has {info["largest_components"][0]:,} nodes. {info["isolated"]:,} nodes have no edges. '
    page += f'Of {info["types"]["sign"]:,} sign nodes, {info["sign_nodes_with_object_edges"]:,} have an object link. '
    page += 'A shared catalogue can connect signs without any shared history.</p>'
    page += table(("Source", "Train", "Held", "Sign types", "Occurrences", "Site known", "Period known"), rows)
    return page+'<p class="minor">Counts of training, held, located and dated records refer to source parents. Each parent can contain several intact sequences. Rosetta words have a separate section split.</p></details>'


def _claims(folder, results):
    phases = ("P113" if "P113-full" in results else "P107", "P109", "P110")
    cards = [(phase, n, p) for phase in phases for n, p in evidence.patterns(folder, results, phase)]
    if not cards:
        return ""
    cards.sort(key=lambda v: (not v[2].get("survives"), v[2]["validation_p_max"], v[2]["p_max"], -v[2]["validation"]))
    page = '<h2 id="review">Which candidates hold up?</h2>'
    page += '<p>Open a candidate for its witnesses and objections. + means the signs appear on one object. An arrow follows catalogue order. An ellipsis skips one sign. Uppercase syllables beside Linear A codes come from a Linear B catalogue lookup after scoring. They are comparison labels.</p>'
    page += '<p class="minor">The corrected p-values compare excess counts against the largest excess in shuffled trials within each search. They do not cover every study here. A candidate can pass the first screen and still depend on one site.</p>'
    page += '<div class="filters"><input id="find" aria-label="Find a sign or object" placeholder="Find a sign, site or object"><select id="script" aria-label="Writing system"><option value="">All scripts</option><option>Linear A</option><option>Linear B</option></select><button id="clear">Reset</button></div><small id="count"></small>'
    for phase, name, item in cards:
        label = escape(evidence.label(name))
        text = escape(evidence.describe(item))
        if hint := evidence.catalogue(name, item):
            text += " · " + escape(hint)
        badge = '<span class="mark">Passed challenges</span> ' if item.get("survives") else ""
        page += f'<details data-name="{label}" class="match"><summary>{badge}{label} · {text} <small>{phase} · {item["validation"]} held vs {item["validation_expected"]:.2f} expected</small></summary>'
        page += table(("Panel", "Observed", "Shuffled mean", "Corrected p"),
                      [("Training", item["train"], f'{item["expected"]:.2f}', f'{item["p_max"]:.3f}'),
                       ("Validation", item["validation"], f'{item["validation_expected"]:.2f}', f'{item["validation_p_max"]:.3f}')])
        page += f'<p>Appeared in {item["selected_nominations"]} of the 3 smaller training searches.</p>'
        if challenge := item.get("challenge"):
            sites = ", ".join(f"{site.title()} ({n})" for site, n in sorted(challenge["by_site"].items()))
            page += '<p>Held locations · '+escape(sites or "No matches")+'</p>'
            if "outside_opportunities" in challenge:
                page += f'<p class="minor">Outside the largest training site, {challenge["outside_opportunities"]} of {challenge["outside_n"]} held records contained the required signs together in a run long enough for this order.</p>'
        if "recurring_sites" in item:
            page += '<p>Sites represented in both splits for this sign · '+escape(", ".join(item["recurring_sites"]) or "None")+'</p>'
        for field, title, cls in (("for_evidence","Supporting evidence","plus"), ("against_evidence","Challenges","minus")):
            if item.get(field):
                page += f'<p class="{cls}"><b>{title}</b><br>'+escape(" ".join(item[field]))+'</p>'
        for field, title in (("validation_parents","Held objects"), ("training_parents","Training objects")):
            page += f'<p class="minor"><b>{title}</b> · '+escape(", ".join(item[field]) or "None")+'</p>'
        page += '</details>'
    return page + FILTER


def _roles(folder, results):
    pairs = evidence.detail(folder, results, "P108").get("pairs", [])
    if not pairs:
        return ""
    rows = []
    for p in pairs:
        if "profile" not in p:
            continue
        score, control = p["profile"]["value"], p["frequency_matched_shuffle"]["value"]
        example = p.get("top")
        text = example["left_sign"]+" ↔ "+example["right_sign"] if example else "—"
        rows.append((evidence.label(p["left"]), evidence.label(p["right"]), f"{score:.3f}", f"{control:.3f}",
                     f"{score-control:+.3f}", f'{p["profile"]["covered_weight"]/p["held_queries"]:.1%}', text))
    page = '<h2 id="roles">How similar are their roles?</h2><p>P108 compares boundaries, repetition and neighbour diversity across scripts. A rank of 0.70 beats 70% of alternatives on held objects. Unsupported cases receive 0.50. Compare each rank with its frequency-matched shuffle.</p>'
    page += table(("Script", "Compared with", "Mean rank", "Shuffle", "Difference", "Coverage", "Example"),
                  sorted(rows, key=lambda r: -float(r[4])))
    return page + '<p class="minor">Full fits, both directions. Each illustration is a close training match with enough held examples to examine. A shared structural role cannot establish a reading or common ancestry.</p>'


def _rosetta(folder, results):
    info = evidence.detail(folder, results, "P111").get("directions", {})
    if not info:
        return ""
    rows = []
    for code, analysis in info.items():
        scores = analysis["top1"]
        item = analysis.get("top")
        example, credit = "—", "—"
        if item:
            example = item["source_form"]+" → "+item["target_form"]
            credit = {None:"Unlinked", 0:"Disagrees", 1:"Matches"}[item["credit"]]
        rows.append((code[0]+" → "+code[1], analysis["linked"], *(f"{scores[k]:.2%}" for k in ("position", "shuffled", "combined")),
                     example, credit))
    page = '<h2 id="words">Could the model recover Rosetta word links?</h2><p>P111 hides editorial links while keeping the supplied section pairs. H is hieroglyphic Egyptian, D is Demotic Egyptian and G is Ancient Greek. Each full score measures top-choice credit on withheld sections.</p>'
    page += table(("Direction","Queries","Position","Shuffled","Combined","Review example","Editorial link"), rows)
    return page+'<p class="minor">Each example is a high-margin change prompted by the graph, chosen before seeing the editorial links. Unlinked words lack a judgement. The examples include transliterations and do not show independent decipherment.</p>'


def _models(folder, results):
    page = ""
    for phase, sides, methods, title in (
        ("P112", ("next",), ("frequency", "neighbours", "node2vec", "rgcn", "gat"), "Does a graph model beat direct counts?"),
        ("P114", ("earlier", "later"), ("frozen", "fresh", "cumulative", "shuffled", "pooled", "pooled_neighbours"), "What does replay preserve?")):
        data = evidence.detail(folder, results, phase).get("scripts", {})
        if not data:
            continue
        page += f'<h2 id="{phase}">{title}</h2><p>{phase} · Full next-sign accuracy, giving each eligible parent equal weight.</p>'
        if phase == "P114":
            page += '<p>Linear A uses Haghia Triada first and other known sites second. Other scripts use two groups assigned by a hash. Earlier and later describe learning order. Replay reuses earlier training pairs seen on at least two parents. Pooled uses all training edges.</p>'
        for side in sides:
            rows = []
            comparisons = []
            for name, item in data.items():
                panel = item["panels"][side]
                scores = panel["scores"]
                for kind, pair in panel["contrasts"].items():
                    if pair["interval95"] and (kind.endswith("_minus_neighbours") or kind.startswith("cumulative_minus_")):
                        lo, hi = pair["interval95"]
                        comparisons.append((evidence.label(name), kind.replace("_minus_"," − "),
                                            f'{pair["delta"]*100:+.2f}', f"{lo*100:+.2f} to {hi*100:+.2f}",
                                            pair["improved"], pair["declined"]))
                values = [f'{fmean(scores[k]["per_parent"]):.2%}' if k in scores else "—" for k in methods]
                rows.append((evidence.label(name), len(panel["parents"]), *values))
            labels = ("Frequency","Counts","Node2Vec","R-GCN","GAT") if phase=="P112" else ("Frozen","Fresh","Replay","Shuffled","Pooled","Pooled counts")
            page += table((side.capitalize(), "Parents", *labels), rows)
            if comparisons:
                page += f'<details><summary>Paired differences · {side}</summary>'
                page += '<p class="minor">Percentage points. Intervals resample held parents 999 times with one model seed. The last two columns count parents. The intervals are descriptive and do not correct for testing many models.</p>'
                page += table(("Script", "Comparison", "Gain", "95% interval", "Better", "Worse"), comparisons)+'</details>'
    return page


def overview(output, plan, progress, results):
    tag = "CPU verification" if plan["public_only"] else "GPU queue"
    info = json.loads((output / audit.AUDIT).read_bytes())
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PictoGlyph · Independent graph discovery</title><style>{STYLE}{EXTRA}</style></head><body><main>
<header><small>PICTOGLYPH &nbsp; / &nbsp; P107–P114 &nbsp; / &nbsp; {tag}</small>
<h1>Which sign relationships recur?</h1>
<p>{progress["completed"]} of {progress["planned"]} development runs verified · Three selected samples and one full fit per study · Reserved tests excluded</p>'''
    if info:
        def for_count(k):
            return sum(row[k] for row in info["panels"].values())
        cards = ((for_count("parents"), "Source records"), (for_count("occurrences"), "Sign occurrences"),
                 (for_count("adjacent"), "Adjacent pairs"), (len(info["panels"]), "Sign corpora"))
        page += '<div class="stats">' + ''.join(f'<span><b>{n:,}</b>{text}</span>' for n, text in cards) + '</div>'
    page += '<nav>'
    for phase, link, title in (("P107","review","Candidates"), ("P108","roles","Across scripts"), ("P111","words","Rosetta"),
                               ("P112","P112","Models"), ("P114","P114","Retention"), (None,"all","Results")):
        if not phase or phase+"-full" in results:
            page += f'<a href="#{link}">{title}</a>'
    page += '</nav></header><section>'
    page += '<article><b>How to read this study</b><p class="guide">The models search for relationships without being given a target sign or translation. The research design specifies what kinds of patterns they can find. These development records have appeared in earlier studies. A successful check suggests a candidate for independent study.</p></article>'
    if info:
        page += _coverage(info)
    if "P113-full" in results:
        parts = []
        for name, block in evidence.detail(output, results, "P113").get("scripts", {}).items():
            items = block.get("patterns", [])
            if block["status"] == "COMPLETE":
                parts.append(f'{evidence.label(name)} · {sum(p["survives"] for p in items)} of {len(items)}')
        page += '<h2>Passed every P113 challenge</h2><p>'+" &nbsp; · &nbsp; ".join(map(escape, parts))+'</p>'
    page += _claims(output, results) + _roles(output, results) + _rosetta(output, results) + _models(output, results)
    page += '<h2 id="all">Selected and full results</h2><p>Selected runs use a quarter of training parents, or half the eligible Rosetta training sections. All four runs share the evaluation questions for each matched comparison. SD describes variation across selected samples. Δ is full minus selected mean.</p>'
    for name, block in evidence.detail(output, results, "P110").get("scripts", {}).items():
        if block["status"] == "BLOCKED_DATA":
            page += f'<p class="minus"><b>P110 · {escape(evidence.label(name))}</b> · '+escape(block["reason"])+'</p>'
            for cell in block["training_cells"]:
                page += table(("Site", "Object", "Period", "Training", "Validation"),
                              [(cell["site"].title(), cell["object_type"], period.upper(), r["train"], r["validation"])
                               for period, r in cell["counts"].items()])
    return page
