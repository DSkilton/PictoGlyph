"""Render only verified, paired transfer results and separate them from pool coverage."""
from collections import Counter
import csv
from html import escape
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from ..pg_extended_research.common import csv_write

PHASES = {"cnn": ("P126", "CNN"), "residual": ("P127", "Compact residual"), "resnet18": ("P128", "ResNet-18"),
          "gru": ("P129", "GRU"), "bigru": ("P130", "Bidirectional GRU")}
METHODS = {"shared": "Library pretraining", "scratch": "Labels only", "pixels": "Pixel prototypes",
           "retrieval": "Feature prototypes", "hard": "Hard routing", "soft": "Soft routing",
           "adaptive": "Adaptive routing", "combined": "Combined", "known": "Known alphabet · oracle"}
FIELDS = "phase arch method n top1 top3 equal_script_top1 control_top1 gain_pp control_top3 top3_gain_pp fixed broken oracle chosen scored exposures".split()
SOURCES = dict(labelled="Labelled training", inventory="Image inventory", parquet="Parquet rows")


def _read(path):
    return json.loads(path.read_bytes())


def _check_scores(row, sizes):
    if row["n"] != sum(sizes.values()) or set(row["by_script"]) != set(sizes):
        raise ValueError("Different validation panels")
    for key, n in sizes.items():
        if n <= 0 or row["by_script"][key]["n"] != n:
            raise ValueError("Mismatched validation alphabet counts")
    for score in [row, *row["by_script"].values()]:
        if not 0 <= score["top1"] <= score["top3"] <= 1:
            raise ValueError("Invalid recognition scores")
    for metric in ("top1", "top3"):
        mean = sum(r[metric]*r["n"] for r in row["by_script"].values()) / row["n"]
        if not math.isclose(mean, row[metric], abs_tol=1e-8):
            raise ValueError("Pooled and per-alphabet scores disagree")
    macro = sum(r["top1"] for r in row["by_script"].values()) / len(sizes)
    if not math.isclose(macro, row["equal_script_top1"], abs_tol=1e-8):
        raise ValueError("Invalid equal-alphabet accuracy")


def _check_fit(data, arch, counts, plan, passes, vocabulary):
    panels = counts["labelled"]
    if (data["arch"] != arch or data["epochs"] != plan["epochs"] or data["passes"] != passes
            or data["reserved_test_evaluated"] or data["exposures"] != counts["total"]*passes
            or (passes and data["n_unlabelled"] != counts["total"])):
        raise ValueError("Model differs from study configuration")
    order = data["order"]
    if (set(order) != set(panels["validation"]) or len(order) != len(set(order))
            or data["n_train"] != sum(panels["train"].values())
            or data["n_calibration"] != sum(panels["calibration"].values())):
        raise ValueError("Different alphabet or training panels")
    current = order, data["tokens"], data["names"], data["seed"]
    if vocabulary is not None and vocabulary != current:
        raise ValueError("Model vocabulary, order or seed differs")
    methods = set(data["metrics"])
    if (methods != set(data["methods"]) or methods - METHODS.keys() or "shared" not in methods
            or data["chosen"] not in methods or data["chosen"] == "known"):
        raise ValueError("Unrecognised or unpaired model methods")
    for row in data["metrics"].values():
        _check_scores(row, panels["validation"])
    return current


def _entry(arch, method, score, control, data, total):
    row = dict(phase=PHASES[arch][0], arch=arch, method=method, n=score["n"], top1=score["top1"], top3=score["top3"],
               equal_script_top1=score.get("equal_script_top1", ""), control_top1=control["top1"],
               control_top3=control["top3"], gain_pp=100*(score["top1"]-control["top1"]),
               top3_gain_pp=100*(score["top3"]-control["top3"]), fixed=score.get("fixed", ""),
               broken=score.get("broken", ""), oracle=int(method=="known"), chosen=int(method==data["chosen"]),
               scored=0 if method=="known" else total, exposures=0 if method in ("scratch", "pixels") else data["exposures"])
    return row


def _rows(output, plan, ready, counts):
    summary, scripts, vocabulary = [], [], None
    for arch in PHASES:
        if arch not in ready:
            continue
        data = _read(output / arch / "metrics.json")
        vocabulary = _check_fit(data, arch, counts, plan, plan["passes"], vocabulary)
        methods = dict(data["metrics"])
        if arch != "cnn":
            control = _read(output / (arch+"-control") / "metrics.json")
            _check_fit(control, arch, counts, plan, 0, vocabulary)
            methods["scratch"] = control["metrics"]["shared"]
        baseline = methods["scratch"]
        for method, score in methods.items():
            summary.append(_entry(arch, method, score, baseline, data, counts["total"]))
            for key in data["order"]:
                row = _entry(arch, method, score["by_script"][key], baseline["by_script"][key], data, counts["total"])
                row.update(script=key, train=counts["labelled"]["train"][key])
                for field in ("equal_script_top1", "scored", "exposures"):
                    del row[field]
                scripts.append(row)
    return summary, scripts, vocabulary[2] if vocabulary else {}


def _change(gain):
    tone = "up" if gain > .00001 else "down" if gain < -.00001 else ""
    return f'<b class="{tone}">{gain:+.2f} pp</b>'


def _selector(name, options):
    values = "".join(f'<option value="{k}">{escape(label)}</option>' for k, label in options)
    return f'<select aria-label="Choose {name}" data-switch="{name}">{values}</select>'


def _block(name, key, first, content):
    return f'<div data-{name}="{key}"{"" if first else " hidden"}>{content}</div>'


def _table(headers, rows):
    heading = "".join(f'<th scope="col">{escape(k)}</th>' for k in headers)
    body = "".join("<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>'


def _comparison(summary):
    direct = {r["arch"]: r for r in summary if r["method"]=="shared"}
    controls = {r["arch"]: r for r in summary if r["method"]=="scratch"}
    options = [("top1","Top 1"), ("top3","Top 3"), ("equal_script_top1","Equal alphabet · top 1")]
    heading = '<div class="split"><h2>What did pretraining change?</h2>'+_selector("metric", options)+'</div>'
    legend = '<p class="legend"><span>● Library pretraining</span> <i>◆ Labels only</i> · Accuracy scale from 0 to 100%</p>'
    charts = []
    for metric, _ in options:
        rows = []
        for arch, (phase, label) in PHASES.items():
            if arch not in direct:
                rows.append([f'<small>{phase}</small>{label}', '<em>Pending</em>', "—", "—", "—"])
                continue
            before, after = controls[arch][metric], direct[arch][metric]
            track = (f'<div class="track" aria-hidden="true"><span style="left:{100*min(before,after):.3f}%;'
                     f'width:{100*abs(before-after):.3f}%"></span><i style="left:{100*before:.3f}%"></i>'
                     f'<b style="left:{100*after:.3f}%"></b></div>')
            rows.append([f'<small>{phase}</small>{label}', track, f'{before:.2%}', f'{after:.2%}', _change(100*(after-before))])
        table = _table(["Model", "Accuracy", "Labels only", "Pretrained", "Change"], rows)
        charts.append(_block("metric", metric, metric=="top1", table))
    note = ("Both columns use the same labelled images and number of supervised epochs. The library adds masked image "
            "reconstruction before supervision. Changes are in percentage points. Equal alphabet gives each alphabet one vote. "
            "GRU and bidirectional GRU read rows of ink in a single image. They do not transcribe lines.")
    return '<section id="models">'+heading+legend+"".join(charts)+f'<p>{note}</p></section>'


def _alphabet_table(scripts, names):
    rows = [r for r in scripts if r["method"]=="shared"]
    if not rows:
        return ""
    options = [(k, v[1]) for k,v in PHASES.items() if any(r["arch"]==k for r in rows)]
    tables = []
    for key, _ in options:
        current = sorted((r for r in rows if r["arch"]==key), key=lambda r: r["gain_pp"], reverse=True)
        positives = sum(r["gain_pp"]>0 for r in current)
        declines = sum(r["gain_pp"]<0 for r in current)
        overview = f'<p>{positives} improved · {declines} declined · {len(current)-positives-declines} tied</p>'
        table = _table(["Source alphabet", "Training", "Validation", "Labels only", "Pretrained", "Change", "Top 3"],
                       [[escape(names[r["script"]]), f'{r["train"]:,}', f'{r["n"]:,}', f'{r["control_top1"]:.2%}',
                         f'{r["top1"]:.2%}', _change(r["gain_pp"]), f'{r["top3"]:.2%}'] for r in current])
        tables.append(_block("model",key,key==options[0][0],overview+table))
    return ('<section id="alphabets"><div class="split"><h2>Which alphabets benefited?</h2>'
            +_selector("model", options)+'</div>'+"".join(tables)+'</section>')


def _cnn(summary):
    rows = [r for r in summary if r["arch"]=="cnn"]
    if not rows:
        return ""
    table = _table(["CNN method", "Top 1", "Top 3", "Equal alphabet", "Change", "Fixed", "Broken", "Pool scores"],
                   [[METHODS[r["method"]] + (" <small>Chosen</small>" if r["chosen"] else ""),
                     f'{r["top1"]:.2%}', f'{r["top3"]:.2%}', f'{r["equal_script_top1"]:.2%}', _change(r["gain_pp"]),
                     r["fixed"], r["broken"], f'{r["scored"]:,}'] for r in rows])
    return ('<section><h2>Which CNN method worked best?</h2><p>Calibration chose the marked method before validation. '
            'Fixed and broken count changed answers against labels only. The oracle receives the correct alphabet. '
            'It cannot be selected or used for unlabelled library predictions.</p>'+table+'</section>')


def _coverage(output, counts, plan):
    if not counts:
        return ""
    excluded, scanned, retained = Counter(), Counter(), Counter()
    detail = {}
    with (output / "pool/coverage.csv").open(encoding="utf8", newline="") as file:
        for row in csv.DictReader(file):
            n = int(row["images"])
            scanned[row["source"]] += n
            detail.setdefault((row["source"], row["collection"]), Counter())[row["decision"]] += n
            if row["included"] == "1":
                retained[row["source"]] += n
            else:
                excluded[row["decision"]] += n
    if scanned != Counter(counts["scanned"]) or retained != Counter(counts["kept"]) or sum(retained.values()) != counts["total"]:
        raise ValueError("Coverage differs from pool counts")
    rows = [[escape(SOURCES.get(k,k)), f'{n:,}', f'{retained[k]:,}', f'{n-retained[k]:,}'] for k,n in scanned.items()]
    table = _table(["Source", "Checked", "Included", "Excluded"], rows)
    breakdown = []
    for (source, collection), counts_by_decision in sorted(detail.items(), key=lambda x: -sum(x[1].values())):
        used = counts_by_decision["PASS"] + counts_by_decision["RECOVERED"]
        issues = [f"{escape(k)} · {n:,}" for k,n in counts_by_decision.most_common() if k not in ("PASS", "RECOVERED")]
        breakdown.append([escape(collection), escape(SOURCES.get(source, source)), f"{sum(counts_by_decision.values()):,}",
                          f"{used:,}", f'{counts_by_decision["RECOVERED"]:,}', "<br>".join(issues) or "—"])
    details = _table(["Collection", "Stream", "Checked", "Included", "Recovered", "Exclusions"], breakdown)
    reasons = "".join(f'<li>{escape(k)} · {n:,}</li>' for k,n in excluded.most_common())
    skipped = plan.get("sources",{}).get("skipped",{})
    issues = [f'<li>{escape(k)} · {escape(str(v))}</li>' for k,v in skipped.items()]
    for issue in (plan.get("parquet") or {}).get("issues",[]):
        issues.append("<li>"+escape(" · ".join(str(issue[k]) for k in ("collection","status","count","path") if k in issue))+"</li>")
    info = "".join(issues)
    index = plan.get("index") or {}
    context = ""
    if "candidates" in index:
        context = f' The original inventory listed {index["candidates"]:,} candidates.'
    note = ("The training pool includes labelled training images with their labels hidden during reconstruction. "
            "Checked counts cover the streams that were available. Missing sources and unreadable archives can limit coverage. "
            "Exclusions include any protected or unsupported inputs." + context)
    return ('<section id="coverage"><div class="split"><h2>Which images entered?</h2>'
            '<a href="pool/coverage.csv" download>Coverage CSV ↓</a></div>'
            f'<p>{note}</p>{table}<details><summary>Images used by collection</summary>{details}</details><details><summary>Reasons for exclusion and source issues</summary>'
            f'<ul>{reasons}{info}</ul>'+("" if reasons or info else "<p>No exclusions or source issues recorded.</p>")+
            '</details></section>')


CSS = """
:root{color-scheme:dark;--ink:#edf6ef;--muted:#a4bfb9;--green:#81f1bd;--rule:#2b4641;--card:#102822}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 80% 0%,#164c3b,transparent 500px),#081915;
color:var(--ink);font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:auto;padding:28px 32px 70px}header,nav,.split,.stats,.brand{display:flex;align-items:center;gap:14px}
header,.split{justify-content:space-between;flex-wrap:wrap}.brand{font-size:19px;font-weight:650;letter-spacing:-.5px;gap:9px}
.brand svg{width:31px;color:var(--green)}nav{font-size:14px;flex-wrap:wrap}a{color:var(--green);text-underline-offset:4px}
small,.tag{font:12px ui-monospace,monospace;color:var(--muted);margin-right:10px}td small:not(:first-child){color:var(--green);margin-left:5px}
.tag{color:var(--green);text-transform:uppercase;letter-spacing:2px;margin:42px 0 10px}
h1,h2{letter-spacing:-.04em;line-height:1.15;margin:0}h1{font-size:clamp(34px,5vw,54px);font-weight:620}
h2{font-size:23px;font-weight:580}p,li{color:var(--muted);max-width:90ch}li{overflow-wrap:anywhere}p{margin:12px 0}
.stats{margin:28px 0;display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.stats div{padding:4px 20px;border-left:2px solid var(--rule);color:var(--muted);font-size:14px}
.stats div:first-child{border-color:var(--green)}.stats b{display:block;color:var(--ink);font-size:clamp(23px,3vw,34px);letter-spacing:-1px}
section{background:var(--card);border:1px solid var(--rule);padding:24px 26px;margin:18px 0;border-radius:16px}
select{background:#0a1c17;color:var(--ink);font:inherit;border:1px solid #44635a;padding:8px 12px;border-radius:9px}
a:focus-visible,select:focus-visible,summary:focus-visible{outline:2px solid #fff;outline-offset:4px}
.scroll{overflow:auto;margin:12px 0 0}table{border-spacing:0;border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
td,th{text-align:right;padding:11px 10px;border-bottom:1px solid var(--rule)}th{font-weight:500;color:var(--muted)}
th:first-child,td:first-child{text-align:left;padding-left:0}th:last-child,td:last-child{padding-right:0}
tbody tr:hover{background:#17382e}em{font-style:normal;color:var(--muted)}.legend{font-size:13px}
.up,.legend span{color:var(--green)}.down{color:#ffaf93}.legend i{font-style:normal;color:#f4cb88;margin-left:12px}
.track{background:#304941;position:relative;height:4px;border-radius:4px;margin:0 4px;min-width:215px}
.track span,.track i,.track b{position:absolute;background:var(--green);height:100%}
.track i,.track b{height:10px;width:10px;top:50%;transform:translate(-50%,-50%);border-radius:50%;outline:2px solid var(--card)}
.track i{background:#f4cb88;border-radius:1px;transform:translate(-50%,-50%) rotate(45deg)}
[data-metric] th:nth-child(2){text-align:center;width:40%}
aside{border-left:2px solid #f4cb88;background:#c09c5210;padding:14px 18px;color:#e8dfc5;line-height:1.6}
summary{color:var(--green);cursor:pointer;padding:15px 0 0;overflow-wrap:anywhere}footer{color:var(--muted);font-size:14px}
@media(max-width:740px){main{padding:20px 15px}.stats{grid-template-columns:repeat(2,1fr);gap:16px}
.stats div{padding:0 10px}section{padding:18px 15px}.track{min-width:130px}.split select{width:100%}h2{font-size:21px}}
"""


def _page(plan, counts, summary, scripts, names, coverage, n_ready):
    stats = [(counts["total"], "Images in the pool"), (sum(counts["labelled"]["train"].values()), "Labelled training"),
             (sum(counts["labelled"]["validation"].values()), "Validation images"), (len(counts["labelled"]["validation"]), "Alphabets")]
    cards = "".join(f'<div><b>{n:,}</b>{label}</div>' for n,label in stats)
    status = f'{n_ready} of {len(PHASES)} model comparisons verified'
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PictoGlyph · Full library study</title><style>{CSS}</style></head>
<body><main><header><div class="brand"><svg aria-hidden="true" viewBox="0 0 36 36" fill="none" stroke="currentColor" stroke-linecap="round" stroke-width="2.5">
<path d="M6 31V7q0-3 3-3h12a10 10 0 0 1 0 20h-8m0 7V11h8a3 3 0 1 1 0 6h-2"/><circle cx="27" cy="30" r="2" fill="currentColor"/></svg>PictoGlyph</div>
<nav><a href="summary.csv" download>Summary CSV ↓</a><a href="alphabets.csv" download>Alphabets CSV ↓</a>
<a href="#coverage">Coverage</a></nav></header>
<div class="tag">P124–P131 · Development study</div><h1>Learning from the image library</h1>
<p>{status} · {escape(str(plan['device']).upper())} · Library passes {plan['passes']} · Supervised epochs {plan['epochs']}</p>
<div class="stats">{cards}</div>
{_comparison(summary)}
<aside>Every prediction must use a class from the labelled vocabulary. Even a high score can misidentify an unfamiliar script.
Pool predictions are for inspection. Accuracy comes from the separate labelled validation images.</aside>
{_alphabet_table(scripts, names)}{_cnn(summary)}{coverage}
<footer>Private offline report · P124 source scope · P125 image pool · P126–P130 transfer · P131 comparisons and predictions<br>
One training seed per comparison. Reserved test data remains separate.</footer></main>
<script>
for (const select of document.querySelectorAll("[data-switch]")) {{
  const name=select.dataset.switch;
  const update=()=>document.querySelectorAll("[data-"+name+"]").forEach(el=>el.hidden=el.dataset[name]!==select.value);
  select.addEventListener("change",update);
  update();
}}
</script></body></html>"""


def refresh(output: Path, plan: dict, ready: list) -> None:
    output = Path(output)
    if set(ready)-PHASES.keys() or len(set(ready)) != len(ready):
        raise ValueError("Unknown or repeated completed model")
    counts = _read(output / "pool/counts.json")
    if counts.get("reserved_test_evaluated") or not counts["total"]:
        raise ValueError("Expected a non-empty development pool")
    summary, scripts, names = _rows(output, plan, ready, counts)
    page = _page(plan, counts, summary, scripts, names, _coverage(output, counts, plan), len(ready))
    fields = [k for k in FIELDS if k not in ("equal_script_top1", "scored", "exposures")]
    with TemporaryDirectory(dir=output) as folder:
        stage = Path(folder)
        csv_write(stage / "summary.csv", summary, FIELDS)
        csv_write(stage / "alphabets.csv", scripts, ["script", "train", *fields])
        (stage / "index.html").write_text(page, encoding="utf8")
        for filename in ("summary.csv", "alphabets.csv", "index.html"):
            (stage / filename).replace(output / filename)
