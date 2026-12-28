"""Headlines for the two distinct domains, with the controls kept beside every method."""
from html import escape
from ..pg_pattern_research.view import STYLE
from .study import PHASES


def overview(output, plan, progress, highlights, results):
    tag = "CPU" if plan["public_only"] else "GPU queue"
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PictoGlyph · Cumulative learning</title><style>{STYLE}</style><body><main><header>
<small>PICTOGLYPH &nbsp; / &nbsp; P100–P106 &nbsp; / &nbsp; {tag}</small>
<h1>What survives the next update?</h1><p>{progress["completed"]} of {progress["planned"]} development runs verified · Three selected samples and one full fit · Reserved tests sealed</p></header><section>
<p>Masked signs in Linear A. The first batch comes from Haghia Triada, the second from other sites. Learning order is simulated. Both development panels have appeared in earlier experiments.</p>
<article><b>Compare each method within each site panel.</b> Each object contributes one vote. Shared training samples do not provide independent replications. A gain on one panel can hide a loss on the other. No model is deployed by this study.</article>'''
    for side, name in (("old","First site · retention"),("new","Other sites · transfer")):
        page += f'<h2>{name}</h2><div><table><thead><tr><th>Study<th>Objects<th>Method<th>Control<th>Selected<th>Full<th>Full control<th>Full gain</tr></thead><tbody>'
        for r in highlights:
            if not r["dataset"].endswith("-"+side) or r["metric"]!="equal_parent_top1":
                continue
            page += f'<tr><th>{r["phase"]} · {escape(PHASES[r["phase"]])}<td>{r["n"]}<td>{escape(r["method"])}<td>{escape(r["control"])}'
            page += ''.join(f'<td>{r[k]:.2%}' for k in ("selected_mean","full","full_control"))
            css = "gain" if r["full_gain"]>=0 else "fail"
            page += f'<td class="{css}">{100*r["full_gain"]:+.2f} pp</tr>'
        page += '</tbody></table></div>'
    return page+'<h2>Full comparisons</h2><p>SD describes selected fits. Δ is the full score minus the selected mean. Scores below use a zero to one scale. Expand each study to inspect the controls and diagnostics.</p>'
