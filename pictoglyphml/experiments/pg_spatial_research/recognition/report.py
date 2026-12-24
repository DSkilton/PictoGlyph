"""Private, self-contained review of recognition after synthetic damage."""
import re
from collections import defaultdict
from html import escape


_STYLE = """
* {box-sizing:border-box}
body {margin:0;background:#f1f5f4;color:#17323a;font:16px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main {max-width:1140px;margin:auto;padding:clamp(14px,4vw,44px)}
header,section {padding:clamp(16px,3vw,30px);margin-bottom:20px;border-radius:14px}
header {background:#16313a;color:white}
header small {color:#9ce6d2;letter-spacing:.1em;text-transform:uppercase;font-weight:700}
h1 {font:normal clamp(28px,5vw,42px) Georgia,serif;margin:12px 0}
h2,p {margin:0 0 12px}
section {background:white;border:1px solid #d9e3e0}
table {width:100%;border-collapse:collapse;font-size:14px;text-align:right}
th,td {white-space:nowrap;padding:10px 8px;border-bottom:1px solid #d9e3e0}
th:first-child {text-align:left}
thead {background:#eff4f3;color:#415860}
tbody tr:hover {background:#f7faf9}
.up,.fixed {color:#006456;background:#e1f6ef;font-weight:700}
.down,.broken {color:#913417;background:#fff0e9;font-weight:700}
details {margin-top:16px}
summary {cursor:pointer;color:#006456;font-weight:600}
.gallery {display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,275px),1fr));gap:12px}
figure {margin:12px 0 0;padding:12px;border:1px solid #d9e3e0;border-radius:8px;font-size:14px;overflow-wrap:anywhere}
figure strong {padding:2px 6px;border-radius:4px}
figure img {display:block;width:100%;height:auto;image-rendering:pixelated}
figcaption {display:grid;grid-template-columns:repeat(3,1fr);text-align:center;gap:5px}
figcaption b {display:block}
@media(max-width:875px){
table,tbody {display:block}
thead {position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
tr {display:grid;grid-template-columns:repeat(3,1fr);border:1px solid #d9e3e0;border-radius:8px;margin:10px 0;overflow:hidden}
th,td {padding:6px 4px;text-align:center;border:0}
th:first-child {text-align:center}
td::before,th::before {display:block;content:attr(data-label);font-size:11px;font-weight:500}
}
"""
_COLUMNS = ('Model', 'Train → run', 'Clean', 'Masked', 'Restored', 'Change (pp)', 'Fixed', 'Broken', 'Seeds up')


def _model(row):
    return escape({'cnn': 'CNN', 'grid': 'Grid', 'nca': 'NCA'}.get(row['model'], row['model']))


def _steps(row):
    return f'{int(row["train_steps"])} → {int(row["steps"])}'


def _row(row):
    delta = row['mean_delta_pp']
    tone = 'up' if delta > 0 else 'down' if delta < 0 else ''
    values = (_model(row), _steps(row), f'{row["clean_top1"]:.2%}', f'{row["damaged_top1"]:.2%}',
              f'{row["mean_top1"]:.2%}', f'{delta:+.2f}', f'{row["mean_fixed"]:,.1f}',
              f'{row["mean_broken"]:,.1f}', f'{row["positive_seeds"]:d}/{row["seeds"]:d}')
    cells = [f'<th scope="row" data-label="Model">{values[0]}</th>']
    for label, value in zip(_COLUMNS[1:], values[1:]):
        attr = f' class="{tone}"' if label == 'Change (pp)' and tone else ''
        cells.append(f'<td data-label="{label}"{attr}>{value}</td>')
    return '<tr>' + ''.join(cells) + '</tr>'


def _example(item):
    outcome = item['outcome']
    image = item.get('image') or ''
    if outcome not in ('fixed', 'broken') or not re.fullmatch(r'data:image/png;base64,[A-Za-z0-9+/]+=*', image):
        return ''
    labels = ''.join(f'<span>{name}<b>{escape(str(item[key]))}</b></span>'
                     for key, name in [('clean', 'Clean'), ('damaged', 'Masked'), ('restored', 'Restored')])
    return f"""<figure><p><strong class="{outcome}">{outcome.title()}</strong> · {_model(item)} {_steps(item)}
    · Seed {int(item['seed'])}<br>True label <b>{escape(str(item['truth']))}</b></p>
    <img loading="lazy" src="{image}" alt="Clean, masked and restored glyph from left to right">
    <figcaption>{labels}</figcaption></figure>"""


def render(summaries: list[dict], examples: list[dict]) -> str:
    if not summaries:
        raise ValueError('No recognition summaries to display')
    grouped = defaultdict(list)
    for row in summaries:
        grouped[row['ratio']].append(row)
    header = ''.join(f'<th scope="col">{name}</th>' for name in _COLUMNS)
    sections = []
    for ratio, rows in sorted(grouped.items()):
        body = ''.join(_row(r) for r in sorted(rows, key=lambda r: -r['mean_delta_pp']))
        gallery = ''.join(_example(item) for item in examples if item['ratio'] == ratio)
        if gallery:
            gallery = (f'<details><summary>Inspect changed predictions</summary>'
                       f'<p>The predictions appear below each image. These selected examples illustrate changes.</p>'
                       f'<div class="gallery">{gallery}</div></details>')
        sections.append(f"""<section><h2>{ratio:.0%} mask setting</h2>
        <table aria-label="Top-1 accuracy at {ratio:.0%}"><thead><tr>{header}</tr></thead>
        <tbody>{body}</tbody></table>{gallery}</section>""")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'">
    <title>PictoGlyph · Recognition after restoration</title><style>{_STYLE}</style></head><body><main>
    <header><small>PictoGlyph · Private · Validation only</small><h1>Can the classifier read the restored glyph?</h1>
    <p>One fixed classifier reads the same {summaries[0]['n']:,} validation glyphs across restoration seeds.
    Damage is synthetic. Each row shows average top-1 accuracy and counts per seed.</p>
    Train → run gives the number of restoration steps during training and evaluation.</header>
    <p><b>Change</b> measures restored minus masked accuracy in percentage points.
    <b>Fixed</b> counts wrong predictions that became correct. <b>Broken</b> counts correct predictions that became wrong.
    <b>Seeds up</b> counts seeds with a net improvement.</p>
    {''.join(sections)}</main></body></html>"""
