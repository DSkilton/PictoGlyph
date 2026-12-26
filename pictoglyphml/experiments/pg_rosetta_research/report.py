"""Portable, offline view of the fixed Rosetta Stone diagnostic."""

from html import escape
from pathlib import Path


def table(columns, rows):
    heads = "".join(f'<th scope="col">{escape(h)}</th>' for h in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="scroll" tabindex="0"><table><thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table></div>'


def drawing(text):
    path = Path("/usr/share/fonts/truetype/noto/NotoSansEgyptianHieroglyphs-Regular.ttf")
    fallback = f'<span class="glyph">{escape(text)}</span>'
    if not path.is_file():
        return fallback
    try:
        from fontTools.ttLib import TTFont
        from fontTools.pens.svgPathPen import SVGPathPen
    except ImportError:
        return fallback
    with TTFont(path) as font:
        cmap, glyphs = font.getBestCmap(), font.getGlyphSet()
        x, paths = 0, []
        for char in text:
            if ord(char) not in cmap:
                return fallback
            glyph = glyphs[cmap[ord(char)]]
            pen = SVGPathPen(glyphs)
            glyph.draw(pen)
            paths.append(f'<path transform="translate({x} 0)" d="{pen.getCommands()}"/>')
            x += glyph.width + 90
    return (f'<svg role="img" aria-label="{escape(text)}" viewBox="-40 -1340 {x+50} 1690" fill="currentColor">'
            f'<g transform="scale(1 -1)">{"".join(paths)}</g></svg>')


def heatmap(title, matrix, ids):
    n = len(ids)
    cells = []
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if i == j:
                continue
            strength = min(value/0.25, 1)
            cells.append(f'<rect x="{j}" y="{i}" width="1" height="1" opacity="{strength:.2f}">'
                         f'<title>§{ids[i]} × §{ids[j]} · {value:.3f}</title></rect>')
    return (f'<figure><figcaption>{escape(title)}</figcaption><svg role="img" aria-label="{escape(title)} overlap" '
            f'viewBox="0 0 {n} {n}" shape-rendering="crispEdges" fill="#03504a">{"".join(cells)}</svg></figure>')


def comparison(data, phase):
    baseline = "Position" if phase == "P27" else "Length"
    columns = ["Query → target", "Scored", "Chance", baseline, "Shuffled", "Lexical", "Selected", "Full", "Gain (pp)"]
    rows = []
    for r in data["comparisons"]:
        if r["phase"] == phase:
            rows.append([" → ".join(r["direction"]), f'{r["n"]:,}',
                         *(f'{r[k]:.2%}' for k in ("random", "control_top1", "shuffled", "lexicon_only", "selected_mean", "full")),
                         f'{r["gain_pp"]:+.2f}'])
    return table(columns, rows)


def render(path, data):
    signs = data["signs"]
    stream = data["corpus"]["streams"]
    stats = table(["Version", "Sections", "Tokens", "Distinct forms"],
                  [(f'{s} · {title}', stream[s]["sections"], f'{stream[s]["tokens"]:,}', stream[s]["types"])
                   for s, title in data["streams"].items()])
    marked = max(signs["patterns"], key=lambda p: p["inside_cartouche"] * p["size"])
    examples = data["name_example"]
    hits = table(["Section", "Token index", "Greek prediction", "Link credit"],
                 [(r["section"], r["index"], r["predicted_form"] or "Tie", f'{r["combined"]:g}') for r in examples["rows"]])
    support = " · ".join("x+" + str(i) for i in marked["lines"])
    graphs = data["overlap_graphs"]
    dg = graphs["primary"]["DG"]
    maps = "".join(heatmap(title, matrix, dg["sections"]) for title, matrix in zip(("Demotic", "Greek"), dg["graphs"]))
    graph_table = table(["Pair", "Sections", "Observed r", "Shuffled r", "Length-matched r", "Dot-joined r"],
                        [(" ↔ ".join(pair), r["n"], f'{r["correlation"]:.3f}', f'{r["shuffle"]["mean"]:.3f}',
                          f'{r["within_length_quartiles"]["mean"]:.3f}', f'{graphs["dot_joined"][pair]["correlation"]:.3f}')
                         for pair, r in graphs["primary"].items()])
    meta = data["P29"]
    witnesses = {w["id"]: w["label"] for w in meta["witnesses"]}
    nearest = ", ".join(witnesses[k] for k in meta["rosetta"]["combined"]["all"]["neighbours"])
    ctx = table(["Feature", "Target", "Cases", "Overlap", "Random", "Gain", "Gain outside series"],
                [(r["feature"].title(), r["evidence"], r["n_queries"],
                  *(f'{r[k]:+.3f}' if "gain" in k else f'{r[k]:.3f}'
                    for k in ("mean_similarity", "random_baseline", "gain", "without_same_series_gain")))
                 for r in meta["results"]])
    objects = table(["Witness", "Catalogue date", "Languages"],
                    [(w["label"], w["date"], ", ".join(w["languages"])) for w in meta["witnesses"]])
    variants = {"primary": "Main", "brackets_included": "Brackets included", "dot_joined": "Dot-joined"}
    scores = table(["Reading", "H ↔ D", "H ↔ G", "D ↔ G", "Equal tokens", "Closest with equal counts"],
                   [(variants[key], *(f'{r["frequency_similarity"][k]:.4f}' for k in ("HD", "HG", "DG")),
                     r["matched_counts"]["tokens_per_stream"],
                     ", ".join(" ↔ ".join(k) + f' ({n})' for k, n in r["matched_counts"]["wins"].items()))
                    for key, r in data["P30"].items()])
    blind = data["P30"]["primary"]
    recovery = table(["Hidden version", "Chance", "Length", "Repetition profile", "Permutation tail"],
                     [(data["streams"][s], f'{blind["random"]:.2%}', f'{r["length"]["top1"]:.2%}',
                       f'{r["fusion"]["top1"]:.2%}', f'{r["fusion"]["permutation_tail"]:.3f}')
                      for s, r in blind["holdouts"].items()])
    model = data["alignment"]["GD"]["full"]["P28"]
    count = model["n"]
    assets = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
    content = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PictoGlyph · Reading the Rosetta Stone</title><style>{assets}</style>
<header><div class="wrap"><nav><span>PictoGlyph &nbsp; / &nbsp; Research</span>
<div><a href="#signs">P27</a><a href="#passages">P28</a><a href="#context">P29</a><a href="#blind">P30</a></div></nav>
<div class="eyebrow">Egypt &nbsp; · &nbsp; 196 BCE &nbsp; / &nbsp; development study</div>
<h1>Reading the Rosetta Stone</h1>
<p>Can repeated signs and words reveal how three versions of a decree correspond?
With some passages paired, PictoGlyph can retrieve others. With every pairing hidden, the signal is weak.</p>
<div class="headstats"><div><b>{signs["unicode_signs"]:,}</b>encoded hieroglyphs</div>
<div><b>{count*model["combined"]:g} / {count}</b>Greek passages matched to Demotic</div>
<div><b>{blind["n"]}</b>sections with all three versions</div></div></div></header>
<main class="wrap"><section id="signs"><small>P27 &nbsp; / &nbsp; Signs and words</small>
<h2>A pattern inside royal name rings</h2>
<p>The search read {signs["lines"]} lines of encoded hieroglyphs without seeing any cartouche labels.
One repeated fragment stood out when we checked the labels afterwards.</p>
<div class="example"><div>{drawing(marked["signs"])}</div>
<div><strong>{marked["size"]} signs in sequence</strong><br>{support}<br>
{marked["inside_cartouche"]} of {marked["occurrences"]} occurrences inside cartouches</div></div>
<p class="caption">Linear reading order from the Berlin edition. The stone groups signs spatially.
This fragment alone gives neither a complete name nor its pronunciation. The highest repeat score went to a different sequence outside cartouches.</p>
<h3>Matching Ptolemy’s name in Greek</h3>
<p>In a separate check, we followed the Demotic transcription <b>{escape(examples["source"])}</b> across paired passages.
On <b>{examples["correct"]:g} of {examples["scorable"]}</b> scorable occurrences, the model chose the exact Greek occurrence of
<span lang="grc">Πτολεμαίου</span> linked by the editor. Relative position alone scored {examples["control"]:g}.
Of {examples["total"]} occurrences, {examples["total"]-examples["scorable"]} lacked a retained link. We chose this example after seeing the results.</p>
<details><summary>Inspect the predictions for Ptolemy</summary>{hits}
<p>Indices start at zero. In section 13 a repeated spelling led to the wrong occurrence.</p></details>
<details><summary>What did the model see?</summary>{stats}
<p>H and D use scholarly transcriptions of Egyptian. G uses Greek text.
Each version has a private numbering of word forms. English translations and the editor’s word links are excluded from learning.
The primary analysis omits tokens within square and curly brackets. Word-level scores cover only occurrences with surviving links.</p></details>
<h3>Matching a word inside a known parallel passage</h3>{comparison(data, "P27")}
<p class="caption">H = hieroglyphic Egyptian · D = Demotic Egyptian · G = Ancient Greek.
Top choice with fractional credit for ties. Gain is full minus position, in percentage points.
The combined score uses repeated word associations and relative position. The shuffled control trains on incorrect pairs.</p></section>
<section id="passages"><small>P28 &nbsp; / &nbsp; Passage retrieval</small><h2>Can it find a missing partner?</h2>
<p>For each Greek passage, PictoGlyph chose among {model["min_candidates"]} or {model["max_candidates"]} unseen Demotic passages.
It matched <b>{model["combined"]:.2%}</b>, compared with <b>{model["length"]:.2%}</b> for length alone.
The reverse direction was harder. Some comparisons barely beat the controls or fell behind.</p>
{comparison(data, "P28")}
<p class="caption">Gain is full minus length. Both experiments hold out one contiguous third of eligible sections per fold.
Selected averages three half-training samples. Full uses all remaining pairs. H comparisons have six or seven choices, making direct comparisons across rows unreliable.</p>
<h3>Which parts of the text repeat together?</h3>
<p>Each square compares two sections in the same version. Darker cells mean they have more word forms in common.
Both maps use the same editorial section order. This test needs the passage links but never sees the word links.</p>
<div class="maps">{maps}</div><p class="caption">Rows and columns run from early to late sections. White marks self-comparisons and zero overlap.
Colour reaches its limit at 0.25 Jaccard overlap. Hover to inspect a cell.</p>
{graph_table}
<p>The Demotic and Greek patterns correlate at <b>r = {dg["correlation"]:.3f}</b>.
Of {dg["repeats"]:,} shuffles within Greek length bands, {dg["within_length_quartiles"]["at_least_observed"]} reached that score.
This exploratory check asks whether passages share similar repetition patterns. Editorial choices and recurring decree formulas can both contribute.</p>
<p class="caption">Pearson correlation of upper triangles. Shuffle columns show mean correlations after permuting entire sections of the second version.
The final column joins forms separated by a dot. These are dependent observations from a single stone.</p></section>
<section id="context"><small>P29 &nbsp; / &nbsp; Historical context</small>
<h2>The closest witness was the {escape(nearest)}</h2>
<p>PictoGlyph ranked other inscriptions by place, date and document type, with language and script labels hidden from ranking.
Excluding members of the same decree series reduced the advantage of combining these clues.</p>
{ctx}<details><summary>See the eight witnesses and scoring method</summary>{objects}
<p>{escape(meta["method"])}</p></details>
<p class="caption">Each overlap compares sets of known labels, on a scale from 0 to 1. {escape(meta["limitations"])}</p></section>
<section id="blind"><small>P30 &nbsp; / &nbsp; Blind recovery</small><h2>What remains when the links disappear?</h2>
<p>Can the two Egyptian versions be grouped just by how often their anonymous tokens recur?
The main reading groups H with D. Joining dot-separated forms and balancing token totals changes the closest pair to H and G.</p>
{scores}
<p class="caption">The three numbers compare sorted frequency distributions on the original totals. Higher values mean more alike.
The last column counts the closest pairs in 200 overlapping, equal-sized samples per reading. These resamples all come from the same stone.</p>
<h3>Finding an anonymous passage with no training pairs</h3>
<p>For each of {blind["n"]} paired passages in two versions, find its counterpart among {blind["n"]} shuffled passages in the third.
The model compares repetition within each version. Its primary scores are close to chance or worse.</p>
{recovery}
<p class="caption">The permutation tail measures how often random reassignment reaches the observed score, with a plus-one correction.
The target text remains available anonymously. The task tests matching, without generating a translation.</p>
<div class="conclusion"><strong>What the evidence supports</strong><p>A reader could use the model to shortlist parallel passages for inspection.
A stronger test would freeze these rules and evaluate them on a separately edited decree with independent expert alignments.</p></div>
</section>
<footer><small>Evidence and attribution</small>
<p><a href="https://github.com/digitalRosettaStoneProject/Ugarit-XML-Files/tree/{data["inputs"]["revision"]}">Digital Rosetta Stone Project · Ugarit synoptic version II</a>.
Alignment by Josephine Hensel, updated by Franziska Naether and Tariq Yousef. English translations excluded.</p>
<p><a href="{data["inputs"]["tei"]}">Humboldt-Universität zu Berlin · Rosetta Stone TEI</a>.
Editors Daniel A. Werning, Eliese-Sophia Lincke and Thanasis Georgakopoulos. Hieroglyph encoding by Lincke, Dora Ehrensperger, Andrea Magliocchi and Werning.
Greek encoding by Tobias Paul and Georgakopoulos. Encodings were filtered, linearised and compared.
Adapted examples and figures under <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.</p>
<p>PictoGlyph · Development only · No reserved test evaluation · No updates to the reference graph.</p>
<details><summary>Input fingerprints</summary><p style="overflow-wrap:anywhere">
Reference catalogue · {data["reference"]["catalogue_sha256"]}<br>
Ugarit XML set · {data["inputs"]["xml_sha256"]}<br>Berlin TEI · {data["inputs"]["tei_sha256"]}</p></details>
</footer></main></html>"""
    path.write_text(content, encoding="utf-8")
