"""Offline development review of recognition under synthetic damage."""
import re
from collections import Counter
from html import escape


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#edf3f2;color:#17323a;font:1rem/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1080px;margin:auto;padding:clamp(10px,3vw,32px)}
header,section,aside{background:white;border-radius:14px;padding:clamp(14px,3vw,28px);margin-bottom:18px}
header{background:#13343a;color:white}small{color:#9fe4cb;font-weight:700;letter-spacing:.08em}
h1{font:normal clamp(28px,5vw,42px) Georgia,serif;margin:8px 0}
h2,p{margin:0 0 12px}h2{font-size:1.28rem}
div{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.92rem;text-align:right}
th,td{border-bottom:1px solid #e0e6e6;padding:8px;min-width:5em}
th:first-child{text-align:left;overflow-wrap:anywhere}thead{background:#eef3f3}
.up{background:#e1f6ef;color:#005147}.down{background:#ffeddf;color:#812f17}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,175px),1fr));gap:10px}
figure{margin:0;text-align:center;background:#edf3f2;padding:6px;font-size:.9rem;overflow-wrap:anywhere}
img{width:100%;height:auto;image-rendering:pixelated}
summary{cursor:pointer;color:#006456;font-weight:600;padding:8px 0}
aside{border-left:5px solid #197865}aside.down{border-color:#9a3805}
"""


def _pct(value):
    return '—' if value is None else f'{value:.2%}'


def _pp(value):
    return '—' if value is None else f'{value:+.2f}'


def _table(title, headers, rows):
    body = []
    for row in rows:
        cells = []
        for i, value in enumerate(row):
            tag = 'td' if i else 'th'
            tone = ''
            if headers[i].endswith('(pp)') and value != '—':
                tone = 'up' if float(value) > 0 else 'down' if float(value) < 0 else ''
            attr = '' if i else ' scope="row"'
            if tone:
                attr += f' class="{tone}"'
            cells.append(f'<{tag}{attr}>{escape(str(value))}</{tag}>')
        body.append('<tr>' + ''.join(cells) + '</tr>')
    if not body:
        return '<p>No matching results available.</p>'
    labels = ''.join(f'<th scope="col">{name}</th>' for name in headers)
    return f"""<div tabindex="0" role="region" aria-label="{title}"><table aria-label="{title}">
    <thead><tr>{labels}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"""


def _square(row):
    return row.get('shape', 'square') == 'square' and row['ratio'] == .4


def _target(row):
    return (row['model'], row['train_steps'], row['steps']) == ('nca', 8, 16)


def _manuscripts(rows, contrasts):
    paired = {r['group']: r for r in contrasts if _square(r) and r['reference'] == 'damaged'}
    shown = [r for r in rows if _square(r) and _target(r)]
    intro = ''
    if paired:
        row = next(iter(paired.values()))
        intro = f"""<p>Glyph-weighted gain <b>{_pp(row['pooled_delta_pp'])} pp</b> · Giving each manuscript equal weight
        <b>{_pp(row['equal_group_delta_pp'])} pp</b>. The last column recalculates the pooled gain without that manuscript.</p>"""
    return intro + _table('Manuscript sensitivity', ('Manuscript', 'Glyphs', 'Damaged', 'Restored', 'Gain (pp)', 'Omit (pp)'),
                          ((r['group'], r['n'], _pct(r['damaged_top1']), _pct(r['mean_top1']), _pp(r['mean_delta_pp']),
                            _pp(paired.get(r['group'], {}).get('without_group_delta_pp'))) for r in shown))


def _steps(rows):
    runs = {(r['steps'], r['train_steps']): r for r in rows if _square(r) and r['model'] == 'nca'}
    values = []
    for step in sorted({k[0] for k in runs}):
        row = [step]
        for train in (8, 16):
            r = runs.get((step, train), {})
            row.extend((_pct(r.get('mean_top1')), _pp(r.get('mean_delta_pp')), _pct(r.get('masked_ink_iou'))))
        values.append(row)
    return _table('NCA step sweep', ('Run steps', 'Train 8', 'Gain 8 (pp)', 'Ink IoU 8', 'Train 16', 'Gain 16 (pp)', 'Ink IoU 16'), values)


def _shapes(rows, examples):
    reference = {(r['ratio'], r['shape']): r['mean_top1'] for r in rows if r['model'] == 'cnn'}
    cases = sorted((r for r in rows if _target(r)), key=lambda r: (r['ratio'], r['shape']))
    table = _table('Damage shapes', ('Mask', 'Area', 'Ink hidden', 'Damaged', 'CNN', 'NCA', 'NCA gain (pp)'),
                   ((f"{r['shape'].title()} {r['ratio']:.0%}", _pct(r['masked_fraction']), _pct(r['lost_ink_fraction']),
                     _pct(r['damaged_top1']), _pct(reference.get((r['ratio'], r['shape']))), _pct(r['mean_top1']),
                     _pp(r['mean_delta_pp'])) for r in cases))
    gallery = []
    for ex in examples:
        image = ex.get('image') or ''
        if re.fullmatch(r'data:image/png;base64,[A-Za-z0-9+/]+=*', image):
            gallery.append(f"""<figure><img src="{image}" alt="Clean, damaged and restored glyph from left to right">
            <figcaption>{escape(ex['shape'].title())} · {ex['ratio']:.0%}</figcaption></figure>""")
    if gallery:
        table += f"""<p>First glyph, seed 17 · Clean → damaged → restored</p><div class="gallery">{''.join(gallery)}</div>"""
    return table


def _policies(rows):
    names = {'damaged': 'Keep damaged', 'restored': 'Always restore', 'lomo_exploratory': 'Other manuscripts'}
    names.update({f'margin_{i}': f'Gain > {i} pp' for i in (0, 10, 20)})
    return _table('Confidence decisions', ('Policy', 'Top-1', 'Gain (pp)', 'Switched / disagreed', 'Fixed', 'Broken', 'Breaks avoided', 'Fixes lost'),
                  ((names.get(r['policy'], r['policy']), _pct(r['mean_top1']), _pp(r['mean_delta_pp']),
                    f"{r['mean_accepted_changes']:.1f} / {r['mean_changed']:.1f}", f"{r['mean_fixed']:.1f}",
                    f"{r['mean_broken']:.1f}", f"{r['mean_avoided_breaks']:.1f}", f"{r['mean_missed_fixes']:.1f}")
                   for r in rows if _square(r) and _target(r)))


def _pairs(examples):
    cards = []
    for example in examples:
        for item in example.get('matches', []):
            if not re.fullmatch(r'data:image/png;base64,[A-Za-z0-9+/]+=*', item['image']):
                continue
            cards.append(f"""<figure><b>{escape(example['shape'].title())} · {escape(item['outcome'])}</b>
                <img src="{item['image']}" alt="Damaged query, restored query, nearest clean sign in another manuscript">
                <figcaption>{escape(item['query'])} → {escape(item['neighbour'])} · cosine {item['cosine']:.3f}<br>
                {escape(item['group'])} → {escape(item['other_group'])}</figcaption></figure>""")
    if not cards:
        return ''
    return f"""<details><summary>Inspect close matches and misleading lookalikes</summary>
    <p>Damaged query → restored query → closest clean glyph in another manuscript. First match and first mismatch
    with known labels per shape, where available, for seed 17. These examples illustrate outcomes.</p>
    <div class="gallery">{''.join(cards)}</div></details>"""


def _retrieval(rows, examples):
    cases = sorted((r for r in rows if r['ratio'] == .4), key=lambda r: r['shape'])
    if not cases:
        return ''
    table = _table('Cross-manuscript retrieval', ('Shape', 'Supported', 'Clean', 'Damaged', 'Restored', 'Gain (pp)'),
                   ((r['shape'].title(), f"{r['supported']:,} / {r['n']:,}", _pct(r['clean_top1']), _pct(r['damaged_top1']),
                     _pct(r['mean_top1']), _pp(r['mean_delta_pp'])) for r in cases))
    return f"""<section><h2>Can we find the same sign in another manuscript?</h2>
    <p>NCA 8 → 16 · 40% mask. Each query searches clean validation glyphs from other manuscripts only.
    Cosine similarity ranks images without the query label. Scores show how often the closest match has the same known sign.
    Support counts queries with a matching label in another manuscript. Visual resemblance alone cannot establish a historical link.</p>
    {table}{_pairs(examples)}</section>"""


def _context(context):
    rows = context.get('rows', [])
    if not rows:
        return f"<p>{escape(str(context.get('status', 'Unavailable')))}</p>"
    counts = Counter(r['status'] for r in rows)
    summary = ' · '.join(f'{count} {escape(key)}' for key, count in sorted(counts.items()))
    table = _table('Prior context jobs', ('Job', 'Target', 'Control', 'Weight', 'Status', 'Top-1', 'Reason'),
                   ((r['job_id'], r.get('field') or (f"{r['band']} years" if r.get('band') else r['family']),
                     r.get('control') or '—', r['weight'] if r.get('weight') is not None else '—',
                     r['status'], _pct(r.get('top1')), r.get('reason') or '—') for r in rows))
    return f'<details><summary>{summary}</summary>{table}</details>'


def render(p1, contrasts, comparisons, policies, examples, context, warnings, retrieval=()):
    alerts = ''.join(f'<aside class="down">{escape(str(w))}</aside>' for w in warnings)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'">
    <title>PictoGlyph · Restoration robustness</title><style>{_STYLE}</style></head><body><main>
    <header><small>PICTOGLYPH · PRIVATE · VALIDATION ONLY</small><h1>When does restoration help recognition?</h1>
    <p>One frozen classifier reads paired glyphs before and after restoration. Scores and counts are means across restoration
    seeds on the same examples. Gains measure top-1 accuracy against damaged input in percentage points (pp).</p>
    Synthetic gaps cannot establish that a reconstructed stroke is historically accurate.</header>{alerts}
    <section><h2>P1 · Does the gain hold across manuscripts?</h2>
    <p>Original 40% square mask · Neural cellular automaton (NCA) trained for 8 steps and run for 16.</p>
    {_manuscripts(p1, contrasts)}</section>
    <section><h2>P2 · How many steps help?</h2>
    <p>40% square mask · Compare top-1 accuracy with ink overlap inside the gap (intersection over union).</p>
    {_steps(comparisons)}</section>
    <section><h2>P3 · What changes with the shape of the damage?</h2>
    <p>NCA 8 → 16 and convolutional baseline (CNN). Equal mask areas can hide different amounts of ink.</p>
    {_shapes(comparisons, examples)}</section>
    <section><h2>P4 · When should we keep the original prediction?</h2>
    <p>NCA 8 → 16 · 40% square mask. A fixed gate switches a disputed prediction only when the increase in maximum softmax
    exceeds its margin. These scores are uncalibrated. The exploratory rule selects a policy on the other manuscripts.</p>
    {_policies(policies)}</section>
    {_retrieval(retrieval, examples)}
    <aside><h2>Earlier contextual experiments</h2>
    <p>Manuscript IDs group the restoration results. These image models do not predict origin, date or meaning.</p>
    {_context(context or {})}</aside></main></body></html>"""
