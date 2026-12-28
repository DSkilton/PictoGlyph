"""Offline review of a shared scorer, script specialists and two routing rules."""
from html import escape
from statistics import fmean


NAMES = {
    "linear-a": "Linear A", "linear-b": "Linear B", "indus": "Indus", "coptic": "Coptic",
    "cuneiform": "Cuneiform", "egyptian-tomb-texts": "Egyptian tomb texts",
    "rosetta-H": "Rosetta · Hieroglyphic", "rosetta-D": "Rosetta · Demotic", "rosetta-G": "Rosetta · Greek",
    "sicily-greek": "I.Sicily · Greek", "lire": "LiRE · Latin",
}

STYLE = """
:root{--ink:#163531;--muted:#506965;--line:#dbe6e1;--green:#09735d;--slate:#7b8c9c;--soft:#eef5f1}
*{box-sizing:border-box}
body{margin:0;background:#f2f5f2;color:var(--ink);font:16px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1080px;margin:auto;padding:28px 24px 44px}
header,section{border-radius:18px;background:white;padding:clamp(16px,3vw,32px)}
header{background:#0e3732;color:white}
section{border:1px solid var(--line);margin:16px 0}
h1,h2,h3,p,dl,dd{margin:0}
h1{font-size:clamp(29px,4vw,44px);line-height:1.1;letter-spacing:-.04em;margin:14px 0 12px}
h2{font-size:clamp(22px,3vw,28px);line-height:1.2;letter-spacing:-.03em}
h3{font-size:18px}
p{color:var(--muted);max-width:80ch;margin-top:9px}
header p{color:#d8eae4}
.brand,.brand b,.heading,.controls,.legend,.stream{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.brand,.heading,.stream{justify-content:space-between}
.brand{font-size:13px;letter-spacing:.06em;color:#a1e0cf}
.brand b{font-size:16px;letter-spacing:0;color:white}
.totals,.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.totals{padding-top:16px;border-top:1px solid #386059;margin-top:20px;color:#c1dbd5}
dt,small,.legend,.scale,.minor{font-size:14px}
dd{font-weight:700;font-size:20px}
.totals dd{color:white;font-size:clamp(19px,3vw,27px)}
.controls{background:var(--soft);border-radius:11px;gap:1px;padding:4px}
button{background:none;border:0;font:inherit;color:var(--ink);font-size:15px;font-weight:600;padding:8px 14px;border-radius:8px;cursor:pointer}
button[aria-pressed=true]{background:#145648;color:white}
:focus-visible{outline:3px solid #d59227;outline-offset:2px}
.wrap{margin-top:16px}

.outcome{border-radius:12px;background:#edf7f1;padding:16px}
@media(min-width:901px){.outcome{margin-inline:-16px}.metrics.five{grid-template-columns:repeat(5,1fr)}}
.row{display:grid;grid-template-columns:minmax(180px,1.7fr) repeat(5,minmax(0,1fr)) 94px 16px;gap:16px;align-items:center;text-align:right}
.row>:first-child{text-align:left;overflow-wrap:anywhere}
.row>:first-child small{display:block;color:var(--muted);font-weight:400}
.scale{font-weight:600;color:var(--muted);padding:16px 0 8px}
details{border-top:1px solid var(--line)}
details[open]{background:#f7faf8}
summary{cursor:pointer;padding:14px 0;list-style:none}
summary::-webkit-details-marker{display:none}
summary:hover{background:#f1f7f3}
summary::after{content:"+";font-size:20px;color:var(--green)}
details[open] summary::after{content:"−"}
.row i{display:block;background:#e5ece8;overflow:hidden;margin-top:5px;border-radius:2px}
.row i b{display:block;height:6px;background:var(--slate);border-radius:2px}
.row .shared b{background:#40608f}
.row .specialist b{background:#805da1}
.row .soft b{background:var(--green)}
.row .hard b{background:#a66338}
.row .soft{color:var(--green);font-weight:700}
.row span>small{display:none}
.up{color:var(--green);font-weight:700}
.down{color:#a24421;font-weight:700}
.info{padding:12px 18px 20px;overflow-wrap:anywhere}
.metrics{color:var(--muted);grid-template-columns:repeat(4,1fr);margin:8px 0 16px}
.metrics dd{color:var(--ink);font-size:17px}
.info p,footer{color:var(--muted);font-size:14px}
.example{border:1px solid var(--line);border-radius:12px;padding:14px;background:white;margin:14px 0}
.context{display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:21px;font-weight:600;margin-bottom:12px}
.context b{background:#e6f5ef;border:1px dashed #388574;color:var(--green);padding:0 9px;border-radius:6px}
table{border-collapse:collapse;width:100%;font-size:14px;table-layout:fixed;overflow-wrap:anywhere}
td,th{text-align:right;padding:8px 4px;border-top:1px solid var(--line)}
td:first-child,th:first-child{text-align:left;width:30%}
th{font-weight:500;color:var(--muted)}
td:first-child{font-size:17px}
.transfer{border-top:1px solid var(--line);margin-top:18px;padding-top:20px}
.minor{margin-top:12px}
footer{text-align:center}
[hidden]{display:none!important}
@media(max-width:900px){
main{padding:12px}
.row{grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;text-align:left}
.row>:first-child{grid-column:1/4}
.row strong{grid-column:4/-1;grid-row:1;text-align:right}
.row>:first-child small{display:inline-block;margin-left:7px}
.row span>small{display:block;font-size:13px;color:var(--muted);font-weight:400}
.scale{display:none}
.outcome{margin-bottom:16px}
summary::after{display:none}
summary>:first-child::before{content:"+ ";color:var(--green)}
details[open] summary>:first-child::before{content:"− "}
.metrics{grid-template-columns:repeat(2,1fr)}
}
@media(max-width:510px){
main{padding:8px}
header,section{border-radius:14px;padding:16px 12px}
.brand{font-size:11px}
.controls{display:grid;grid-template-columns:1fr 1fr;width:100%}
button{font-size:14px;padding:9px 3px}
.totals{gap:7px}
.totals dt{font-size:12px}
.row{gap:8px 4px;font-size:clamp(12px,3.7vw,15px)}
.row>:first-child{font-size:15px}
.row>:first-child small{display:block;margin-left:0;font-size:13px}
.row span>small{font-size:12px}
.info{padding:4px 6px 14px}
.outcome{padding:12px}
.example{padding:9px}
table{font-size:12px}
td,th{padding:7px 2px}
td:first-child,th:first-child{width:24%}
td:nth-child(2),th:nth-child(2){width:25%}
.metrics.five{grid-template-columns:repeat(3,1fr)}
.context bdi{min-width:0;overflow-wrap:anywhere}
}
@media print{.controls{display:none}main{max-width:none;padding:0}.wrap[hidden]{display:block!important}section{break-inside:auto}details,.example,.outcome{break-inside:avoid}}
"""
SCRIPT = """
const controls = document.querySelector('.controls');
const buttons = controls.querySelectorAll('button');
const panels = document.querySelectorAll('.wrap');
function selectTask(name) {
    const open = Array.from(document.querySelectorAll('.wrap:not([hidden]) details[open]'), row => row.dataset.index);
    for (const button of buttons) button.setAttribute('aria-pressed', button.getAttribute('aria-controls') === name);
    for (const panel of panels) {
        panel.hidden = panel.id !== name;
        for (const row of panel.querySelectorAll('details')) row.open = open.includes(row.dataset.index);
    }
}
for (const button of buttons) button.addEventListener('click', () => selectTask(button.getAttribute('aria-controls')));
selectTask('next');
controls.hidden = false;
"""

METHODS = (("counts", "Counts"), ("top1", "Shared"), ("specialist", "Script"), ("soft", "Soft"), ("hard", "Hard"))
TASKS = {"next": "Next token", "missing": "Missing token"}


def _name(label):
    return escape(NAMES.get(label, label))


def _pct(value):
    return "—" if value is None else f"{value:.2%}"


def _metrics(entries, cls="metrics"):
    return f'<dl class="{cls}">' + "".join(f'<div><dt>{title}</dt><dd>{text}</dd></div>' for title, text in entries) + "</dl>"


def _score_row(tag, title, caption, values):
    cells = [f'<{tag} class="row"><b>{title}<small>{caption}</small></b>']
    for method, label in METHODS:
        cls = "shared" if method == "top1" else method
        value = values[method]
        score = f"{value:.1%}" if value is not None else "—"
        cells.append(f'<span class="{cls}" title="{label} · {_pct(value)}"><small>{label}</small>{score}'
                     f'<i aria-hidden="true"><b style="width:{(value or 0)*100:.3f}%"></b></i></span>')
    if values["soft"] is None or values["top1"] is None:
        cells.append("<strong>—</strong>")
    else:
        diff = round(100 * (values["soft"] - values["top1"]), 2)
        cls = "up" if diff > 0 else "down" if diff < 0 else ""
        delta = f"{diff:+.2f}" if diff else "0.00"
        cells.append(f'<strong class="{cls}" title="Soft minus shared in percentage points">{delta} pp</strong>')
    return "".join(cells) + f'</{tag}>'


def _averages(rows):
    scored = [r for r in rows if r["n"]]
    if not scored:
        return "<p>No validation queries were eligible.</p>"
    total = sum(row["n"] for row in scored)
    equal = {key: fmean(r[key] for r in scored) for key, _ in METHODS}
    pooled = {key: sum(r[key] * r["n"] for r in scored) / total for key, _ in METHODS}
    labels = "".join(f"<span>{name}</span>" for _, name in METHODS)
    return (f'<div class="row scale"><span>Top choice</span>{labels}<span>Soft − shared</span></div>'
            '<div class="outcome">' +
            _score_row("div", "Equal streams", f"{len(scored)} streams", equal) +
            '<hr style="border:0;border-top:1px solid #cbdfd4;margin:14px 0">' +
            _score_row("div", "All queries", f"{total:,} queries", pooled) +
            '</div>')


def _example(example):
    def context(side):
        return "".join(f"<bdi>{escape(t)}</bdi>" for t in example[side])
    right = example["right"]
    rows = []
    for item in example["predictions"]:
        suffix = f'<td>{item["before_right"]:,}</td>' if right else ""
        rows.append(f'<tr><td><bdi>{escape(item["token"])}</bdi></td><td>{_pct(item["probability"])}</td>'
                    f'<td>{item["frequency"]:,}</td><td>{item["after_left"]:,}</td>{suffix}</tr>')
    header = "<th>Right</th>" if right else ""
    right_note = " Right counts occurrences immediately before the next token." if right else ""
    return (f'<div class="example"><h3>Soft gate example</h3><div class="context">{context("left")}'
            f'<b>?</b>{context("right")}</div><table><thead><tr><th>Token</th><th>Score</th>'
            f'<th>Total</th><th>Left</th>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table>'
            f'<p>Total counts training occurrences. Left counts occurrences immediately after the previous token.{right_note} '
            'Scores rank candidates. They do not establish a reading.</p></div>')


def _details(item, row, examples):
    details = _metrics([
        ("Training tokens", f'{item["train_tokens"]:,}'), ("Training records", f'{item["train_parents"]:,}'),
        ("Vocabulary size", f'{item["vocabulary"]:,}'), ("Training queries", f'{item["fit_queries"]:,}'),
        ("Validation tokens", f'{item["validation_tokens"]:,}'), ("Records scored", f'{row["parents"]:,}'),
        ("Validation queries", f'{row["n"]:,}'), ("Unseen answers", f'{row["unsupported"]:,}'),
    ])
    if not row["n"]:
        return details + "<p>No validation queries for this task.</p>"
    details += '<h3>How the model chose</h3>'
    details += _metrics([("Calibration queries", f'{row["calibration_n"]:,}'),
                          ("Soft · shared", _pct(1-row["weight"])), ("Soft · script", _pct(row["weight"])),
                          ("Hard · choice", "Script" if row["route"] == "specialist" else "Shared")])
    if row["calibration_n"] < 20 or row.get("calibration_parents", 3) < 3:
        details += "<p>Too little calibration evidence. Both gates use the shared scorer.</p>"
    details += '<h3>Top five accuracy</h3>'
    details += _metrics([(label, _pct(row.get("top5" if key == "top1" else key + "_top5"))) for key, label in METHODS], "metrics five")
    details += '<h3>Other top-choice comparisons</h3>'
    details += _metrics([("Frequency", _pct(row["frequency"])), ("Shared, metadata hidden", _pct(row["no_metadata"])),
                          ("Shared, equal records", _pct(row["macro_parent"])), ("Counts, equal records", _pct(row["counts_macro_parent"]))])
    details += '<p>The equal-record scores give each source record the same weight, regardless of its length.</p>'
    return details + "".join(_example(example) for example in examples)


def _transfer(summary, task):
    check = summary.get("transfer")
    if not check or check.get(task) is None:
        return ""
    stream = check["corpus"]
    name = _name(stream)
    shared = summary["streams"][stream][task]["top1"]
    return (f'<div class="transfer"><h3>Can the shared scorer transfer to {name}?</h3>'
            f'<p>We trained a separate comparison scorer with no weight updates from {name}. It reached '
            f'<b>{_pct(check[task])}</b> top-choice accuracy, compared with <b>{_pct(shared)}</b> for the joint fit. '
            f'Both used {name} training counts and its vocabulary. This tests whether the scoring rules carry over '
            'when local examples are available.</p></div>')


def _intervals(summary, task):
    bands = summary.get("intervals_vs_specialist_pp", {}).get(task)
    if not bands:
        return ""
    rows = []
    for method in ("shared", "hard", "soft"):
        entries = [f"<th>{method.title()}</th>"]
        for key in ("equal_stream", "pooled"):
            lo, hi = bands[key][method]
            entries.append(f"<td>{lo:+.2f} to {hi:+.2f}</td>")
        rows.append("<tr>" + "".join(entries) + "</tr>")
    return ('<div class="transfer"><h3>How certain is the difference from specialists?</h3>'
            '<p>Each range estimates the change in accuracy compared with using the script specialist alone, '
            'in percentage points. A range that crosses zero is consistent with either a gain or a loss.</p>'
            '<table><thead><tr><th>Method</th><th>Equal streams</th><th>All queries</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>'
            '<p>95% Bayesian bootstrap intervals from 2,000 paired draws. Each validation record receives one '
            'weight across methods and parallel Rosetta sections move together. This measures variation across '
            'these records for fixed models. It excludes variation from retraining or changing sources.</p></div>')


def _panel(summary, task, title):
    streams = summary["streams"]
    context = ("The model sees up to two preceding tokens." if task == "next" else "The model sees up to two tokens on each side of the gap.")
    parts = [f'<div id="{task}" class="wrap"><h3>{title}</h3><p>{context} '
             'Each bar runs from 0 to 100% accuracy. The difference in percentage points (pp) compares the soft gate with the shared scorer.</p>',
             _averages([item[task] for item in streams.values()]),
             '<p class="minor">The first row gives each stream one vote. The second gives each query one vote, so larger streams carry more weight. '
             'Open a row to inspect its training evidence and gate choices.</p>']
    for i, (name, item) in enumerate(streams.items()):
        row = item[task]
        examples = [e for e in summary.get("examples", ()) if e["corpus"] == name and bool(e["right"]) == (task == "missing")]
        caption = f'{escape(item["unit"])} · {row["n"]:,} queries'
        parts.append(f'<details data-index="{i}">' + _score_row("summary", _name(name), caption, row) +
                     '<div class="info">' + _details(item, row, examples) + '</div></details>')
    return "".join(parts) + _intervals(summary, task) + _transfer(summary, task) + '</div>'


def render(summary):
    streams = summary["streams"]
    specialists = len({item["script"] for item in streams.values()})
    totals = _metrics([
        ("Training tokens", f'{sum(s["train_tokens"] for s in streams.values()):,}'),
        ("Validation tokens", f'{sum(s["validation_tokens"] for s in streams.values()):,}'),
        ("Script specialists", f'{specialists:,}'),
    ], "totals")
    buttons = "".join(f'<button type="button" aria-controls="{key}">{title}</button>' for key, title in TASKS.items())
    panels = "".join(_panel(summary, key, title) for key, title in TASKS.items())
    return f"""<!doctype html>
<html lang="en-GB"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>PictoGlyph · Joint learning across scripts</title><style>{STYLE}</style></head>
<body><main>
<header><div class="brand"><b><svg aria-hidden="true" viewBox="0 0 28 30" fill="none" width="26" height="28" stroke="#91edcd" stroke-width="1.8" stroke-linejoin="round">
<path d="M14 2 26 9v13l-12 6-12-6V9Z M2 9l12 7 12-7 M14 16v12 M8 5l12 7v7 M8 13v6l6 3"/></svg>PictoGlyph</b>
<span>P115 &nbsp; / &nbsp; {escape(summary["device"].upper())} &nbsp; / &nbsp; DEVELOPMENT</span></div>
<h1>One shared model across {len(streams)} streams</h1>
<p>A single neural scorer learns from all the streams together. We also train one specialist per writing system and test when combining their predictions helps.</p>
{totals}</header>
<section><div class="heading"><h2>Which approach works best?</h2>
<div class="controls" hidden role="group" aria-label="Choose a prediction task">{buttons}</div></div>
<p><b>Counts</b> uses neighbouring tokens. <b>Shared</b> uses the joint scorer. <b>Script</b> uses the specialist.
The <b>soft</b> gate blends their scores. The <b>hard</b> gate picks one scorer for each stream and task.</p>
{panels}</section>
<section><h2>What the model learned from</h2>
<p>Each token is a sign, letter, syllabogram or word in its own inventory. A shared set of weights learns how to rank candidates from training counts and available context.
Balancing the loss limits the influence of the largest streams. Greek and Egyptian hieroglyphs each have one specialist working across two different token inventories.</p>
<p>The gates use a separate sample of training records before the final fit. The hard gate picks the better top-choice score and favours the shared scorer on a tie. The soft gate tests script weights from 0% to 100% in ten-point steps, rewarding higher probabilities on the right answers with a small preference for an even blend. Both use the shared scorer alone below 20 supported queries or three records.</p>
<p>The counts comparison smooths local counts with overall frequency. It uses the preceding token for next-token prediction and both immediate neighbours for gaps.</p>
<p>Unseen answers count as misses. Ties receive fractional credit. The validation records are for development, and several Rosetta streams come from the same stone.
Maya has catalogue records but lacks eligible ordered examples here. The results cannot establish translations, origins or shared ancestry.</p>
</section>
<footer>{summary["training_examples"]:,} training examples · {summary["epochs"]} epochs · Seed {summary["seed"]} · Offline report</footer>
</main><script>{SCRIPT}</script></body></html>"""
