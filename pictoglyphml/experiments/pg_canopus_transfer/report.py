"""Offline report. Only short word examples and linearised sign transcriptions appear here."""

from html import escape
from pathlib import Path

from ..pg_rosetta_research import report as style
from ..pg_rosetta_research.report import drawing, table

LABEL = {"DG": "Demotic → Greek", "GD": "Greek → Demotic"}


def bars(row):
    keys = (("Chance", "chance"), ("Length", "length"), ("Shuffled", "shuffled_mean"),
            ("23 sections", "selected_mean"), ("46 sections", "full"), ("Word links", "linked"))
    lines = []
    for title, k in keys:
        colour = "full" if k == "full" else "linked" if k == "linked" else ""
        lines.append(f'<div class="bar {colour}"><span>{title}</span><div><i style="width:{row[k]/0.4:.4%}"></i>'
                     f'</div><b>{row[k]:.2%}</b></div>')
    return f'<article><h3>{LABEL[row["direction"]]}</h3>{"".join(lines)}</article>'


def comparison(data):
    metrics = (("Full model", "full", "full_top3"), ("With word links", "linked", "linked_top3"))
    return table(["Query → target", "Training", "First choice", "In first three"],
                 [[LABEL[r["direction"]], label, f"{r[first]:.2%}", f"{r[three]:.2%}"]
                  for r in data["comparison"] for label, first, three in metrics])


def variant_table(arms):
    return table(["Greek copy", "Direction", "Pairs", "First choice", "In first three"],
                 [["Tanis" if r["cohort"] == "tanis-common" else "Kôm el-Hisn", LABEL[r["direction"]],
                   r["n"], f'{r["top1"]:.2%}', f'{r["top3"]:.2%}']
                  for r in arms if r["cohort"] != "kom-all" and r["method"] == "combined"])


def cases(audit, predictions):
    scores = {(r["id"], r["direction"]): r for r in predictions if r["cohort"] == "kom-all"
              and r["method"] == "combined" and r["arm"] == "full"}
    groups = []
    for row in audit:
        key = row["id"]
        cells = []
        for d in LABEL:
            r = scores[key, d]
            rank = r["first"] if r["first"] == r["last"] else f'{r["first"]}–{r["last"]}'
            cells.append([LABEL[d], r["predicted"], rank, f'{r["top1"]:.2f}'])
        ref = f'Spiegelberg §{row["section"]}, p. {row["page"]} · TLA row {row["tla_row"]} · Greek tokens [{row["kom_start"]}, {row["kom_end"]})'
        note = " ".join(filter(None, (row["note"], row["tanis_note"])))
        groups.append(f'<details><summary>{key} · {escape(row["topic"])}</summary>'
                      f'<p>{escape(ref)}</p><p>{escape(note)}</p>'
                      + table(["Direction", "First choices", "Rank of reference", "First-choice credit"], cells)
                      + '</details>')
    return "".join(groups)


def sign_rows(signs):
    parts = []
    for row in signs:
        lines = ", ".join("x+"+str(i) for i in sorted({v for loc in row["hits"].values() for v in loc}))
        parts.append(f'<div class="example"><div>{drawing(row["signs"])}</div><div>'
                     f'<b>{escape(row["identification"])} · {row["longest"]}/{row["length"]} consecutive signs</b>'
                     f'<div>Rosetta {lines or "—"}</div><div class="caption">{row["reorders_at_least"]} of 999 random orders matched as well or better.</div>'
                     f'<div class="caption">Budge p. {escape(row["Budge"])} · Sethe {escape(row["Sethe"])}</div></div></div>')
    return "".join(parts)


def word_table(rows):
    return table(["Passage", "Proposed label", "Input", "Reference", "Model choice with offset", "Credit"],
                 [[r["id"], r["label"], r["query"], r["expected"], r["lexical_choices"] or "Abstained",
                   f'{r["lexical_top1"]:.2f}'] for r in rows])


def render(data, audit, arms, predictions, words):
    css = Path(style.__file__).with_name("style.css").read_text(encoding="utf-8")
    cover = data["controls"]["DG"]["coverage"]
    by_runs = table(["Direction", "Shared phrase", "Queries", "Length", "Full model", "With word links"],
                    [[LABEL[r["direction"]], "Yes" if r["shares_four"] else "No", r["n"],
                      *(f"{r[k]:.2%}" for k in ("length", "combined", "linked"))] for r in data["runs"]])
    form_stats = table(["Text", "Tokens", "Exact spelling", "After mapping"],
                       [[lab, cover[d]["tokens"], cover[d]["literal"], cover[d]["mapped"]] for d, lab in
                        (("D", "Demotic"), ("G", "Greek"))])
    methods = table(["Direction", "Length alone", "Exact words + length", "Mapped words alone", "Mapped words + length"],
                    [[LABEL[r["direction"]], *(f"{r[k]:.2%}" for k in ("length", "literal", "lexical", "full"))]
                     for r in data["comparison"]])
    word_stats = table(["Direction", "Queries", "No lexical vote", "Position", "Words alone", "Words + position"],
                       [[LABEL[d], w["n"], w["abstentions"], *(f"{w[k]:.2%}" for k in
                         ("position_top1", "lexical_top1", "combined_top1"))] for d, w in data["words"].items()])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PictoGlyph · Rosetta to Canopus</title>
<style>{css}
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(330px,100%),1fr));gap:3%}}
.bar{{display:grid;grid-template-columns:90px 1fr 62px;gap:8px;align-items:center;margin:9px 0;font-size:14px}}
.bar div{{background:#e3e8e1;border-radius:3px;overflow:hidden}}.bar i{{display:block;height:13px;background:#83968d}}
.bar b{{text-align:right;font-variant-numeric:tabular-nums}}.bar.full i{{background:#096751}}.bar.linked i{{background:#b67a21}}
article{{min-width:0}}.bar.full{{color:#045847;font-weight:650}}.charts h3{{margin-top:12px}}
.example>div{{flex:1;min-width:0}}.example svg{{max-height:84px}}.example>div:first-child{{max-width:360px}}
@media(max-width:690px){{.charts{{gap:8px}}nav div{{flex-wrap:wrap}}}}footer p{{overflow-wrap:anywhere}}
</style></head><body><header><div class="wrap">
<nav>PictoGlyph · Research notes<div><a href="#pairs">Passages</a><a href="#words">Words</a>
<a href="#signs">Signs</a><a href="#review">Review</a></div></nav>
<small class="eyebrow">Transfer study &nbsp; / &nbsp; Provisional evidence</small>
<h1>From Rosetta to Canopus</h1>
<p>Can patterns learnt from one decree help a reader find the corresponding passage in another?
The model had to choose among 40 candidates each time.</p>
<div class="headstats"><div><b>{data["n_sections"]}</b>Rosetta section pairs</div><div><b>40</b>Canopus passage pairs</div>
<div><b>29</b>word checks per direction</div><div><b>5</b>sign sequences</div></div></div></header>
<main class="wrap"><section id="pairs"><small>01 &nbsp; / &nbsp; Passage retrieval</small>
<h2>How often was the first choice right?</h2>
<p>PictoGlyph learnt which words tended to occur together in paired Rosetta sections. Its main score
combines those associations with the relative lengths of the two passages. The Canopus candidates were shuffled.
The ranker received no place, date, section order, modern translation or proposed answer.</p>
<div class="charts">{"".join(bars(r) for r in data["comparison"])}</div>
<p class="caption">Both charts use a 0–40% scale. Green shows the full model. Ochre shows a separate model taught
with the editors’ Rosetta word links. Tied answers share credit equally. The two directions reuse the same passages.</p>
<div class="conclusion"><b>A useful shortlist still needs a reader.</b>
<p>The full model improved on length by {data["comparison"][0]["gain_pp"]:.2f} and {data["comparison"][1]["gain_pp"]:.2f} percentage points.
The extra Rosetta links helped the first three choices in both directions. Even then, about half the shortlists missed the proposed match.</p></div>
{comparison(data)}
<details><summary>How the controls work</summary><p>Each smaller training set contains 23 of the 46 paired Rosetta sections.
We averaged three draws with seeds 17, 42 and 73. Each uses the same 40 Canopus queries and candidates. In 99 controls we
broke the Rosetta section pairings and trained again. The control scores are averages.
The number reaching the full model was {data["controls"]["DG"]["at_least_combined"]}/99 for Demotic → Greek and
{data["controls"]["GD"]["at_least_combined"]}/99 in reverse. Shared formulae, selection and dependence between passages limit the inference.</p></details>
<h3>How much does spelling matter?</h3>
<p>Greek accent marks and differences in Egyptian transliteration hide shared vocabulary.
We kept exact matches first and used simple spelling rules to look up unfamiliar forms in the frozen Rosetta vocabulary.</p>
{form_stats}{methods}
<h3>Do repeated phrases explain the result?</h3>
<p>Seven pairs contain a sequence of four or more consecutive words also present in Rosetta after spelling normalisation, in either language.
One Greek window repeats 19 words. The remaining 33 still beat length in both directions. This exploratory check kept all 40 candidates.
Shorter repeated phrases and related subject matter could still help.</p>{by_runs}
<h3>What changes with another copy?</h3>
<p>The main comparison uses Kôm el-Hisn. We repeated it on {data["n_matched"]} passages available in both Greek copies.
{data["n_identical"]} windows have identical tokens. The I.PHI text for Tanis omits the temple ordinals in C26.
These copies provide a consistency check on one decree.</p>{variant_table(arms)}</section>
<section id="words"><small>02 &nbsp; / &nbsp; Word alignment</small><h2>Where the model confuses a name and a title</h2>
<p>Here we supply the paired passage and ask for one word within it. In C13 the same Greek word wins for both the royal title and the name.
The model has no positive word evidence for the other two queries.</p>
{word_table([r for r in words if r["direction"] == "DG" and r["id"] == "C13"])}
<p>The 29 checks cover selected names, places and titles. An abstention scores zero in the words-only column.
Adding position lets the model guess even when no word evidence exists.</p>{word_stats}
{"".join(f'<details><summary>{LABEL[d]} · all lexical choices</summary>'+word_table([r for r in words if r["direction"]==d])+'</details>' for d in LABEL)}</section>
<section id="signs"><small>03 &nbsp; / &nbsp; Hieroglyphs</small><h2>Which sign strings recur?</h2>
<p>We looked for the longest uninterrupted part of each Canopus sequence in the Berlin Rosetta text.
The search respects line breaks and damaged gaps. We supplied the five boundaries from printed editions.
This checks spelling recurrence independently of the word model. The same spelling can refer to different rulers.</p>
{sign_rows(data["signs"])}
<p class="caption">The drawings show the full Canopus sequences in linear reading order.
The counts compare each with 999 random reorders of the same signs. They are descriptive checks on deliberately chosen examples.</p></section>
<section id="review"><small>04 &nbsp; / &nbsp; Editorial review</small><h2>Check each proposed match</h2>
<p>These 40 pairings were assembled with AI assistance using transcriptions, glosses and Spiegelberg’s parallel edition.
The Demotic export lacks manuscript IDs. Specialists still need to confirm attribution and boundaries.
Rows and offsets count from zero. A final bracketed number marks the first excluded Greek token.</p>
{cases(audit, predictions)}</section>
<footer><b>Editions and scope</b>
<p>Local, exploratory research. CPU only. The study leaves the protected test data and the knowledge graph untouched.</p>
<p><a href="https://github.com/digitalRosettaStoneProject/Ugarit-XML-Files">Digital Rosetta Stone Project · Ugarit II</a>,
Josephine Hensel, Franziska Naether and Tariq Yousef. <a href="https://rosettastone.hieroglyphic-texts.net/">Berlin Rosetta Stone edition</a>,
Daniel A. Werning, Eliese-Sophia Lincke and Thanasis Georgakopoulos. Hieroglyphs encoded by Lincke, Dora Ehrensperger, Andrea Magliocchi and Werning.</p>
<p><a href="https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-demotic-v18-premium">TLA Demotic v18</a>,
Günter Vittmann, Simon D. Schweitzer, AV Altägyptisches Wörterbuch and AV Wortschatz der ägyptischen Sprache.
<a href="https://huggingface.co/datasets/GBaker/I.PHI">I.PHI</a>, Sommerschield, Assael et al., PHI via GBaker. Greek IDs 218981 and 218656.</p>
<p><a href="https://archive.org/details/derdemotischetex00spie">Spiegelberg (1922)</a>, pp. 66–76.
<a href="https://opusmagnum.org/wp-content/uploads/2018/05/The-decrees-of-Memphis-and-Canopus-3.pdf">Budge (1904)</a>, pp. 36–40.
<a href="https://archive.org/details/urkundendesaegyp01stei">Sethe, Urk. II</a>, pp. 125–127.
Adapted transcriptions, normalised examples and diagrams under
<a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.</p></footer></main></body></html>"""
