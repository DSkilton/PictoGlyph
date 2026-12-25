"""Offline comparison sheet. No external scripts, uploaded images or fonts."""
from html import escape
from statistics import fmean

from .report import LABELS

NAMES = {'sicily-greek': 'I.Sicily · Greek inscriptions', 'sicily-paired': 'I.Sicily · aligned transliterations',
         'lire': 'LiRE · Latin inscriptions', 'hiragana': 'Hiragana · manuscript catalogue'}
UNITS = {'anchor_top1':'Top 1', 'cosine_gain':'Δ cosine', 'balanced_accuracy':'Balanced accuracy',
         'translation_mrr':'Mean reciprocal rank', 'cue_macro_auc':'Macro ROC AUC', 'masked_top1':'Top 1', 'image_top1':'Top 1'}
PERCENT = {'masked_top1', 'image_top1', 'anchor_top1', 'balanced_accuracy'}
CSS = """
.bar{display:grid;grid-template-columns:60px 1fr 62px;gap:10px;align-items:center;font-size:14px;padding:2px 0}
.bar strong{text-align:right;font-variant-numeric:tabular-nums}.bar>div{background:#edf2ef;height:12px}.bar i{display:block;height:12px}
.barlabel{margin-top:16px;font-weight:600}.light{background:#d2943c}.dark{background:#116a64}
.eyebrow{color:#17665b;letter-spacing:.08em;text-transform:uppercase;font-size:13px;font-weight:650}
*{box-sizing:border-box}body{background:#f5f5ef;color:#182f35;margin:0;font:16px/1.5 system-ui,sans-serif}
main,header>div{max-width:1060px;margin:auto;padding:26px 28px}header{background:#12363a;color:white;border-top:5px solid #efb565}
header p{color:#d1e3df;max-width:800px}h1,h2{font-family:Georgia,serif;font-weight:500;letter-spacing:-.02em;line-height:1.12}
h1{font-size:clamp(34px,5.7vw,63px);margin:20px 0}h2{font-size:31px;margin:10px 0}
h3{font-size:18px;margin:18px 0 5px}p{margin:10px 0 18px}small,.fine,footer{font-size:14px;color:#485e64}
.kicker{letter-spacing:.13em;font-weight:700;font-size:12px;text-transform:uppercase;color:#f4bf72}
nav{display:flex;gap:9px;flex-wrap:wrap}nav a{border:1px solid #73969a;color:white;text-decoration:none;border-radius:4px;padding:6px 9px;font-size:14px}
section{background:white;border:1px solid #d2dcd8;padding:22px;margin-bottom:22px;border-radius:9px}
aside{border-left:4px solid #ce8935;padding:10px 14px;background:#fff6e6;margin:15px 0}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.card{background:#f2f6f4;border-radius:7px;padding:15px}b{color:#105c58}
.value{font-size:23px;font-weight:650;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.up{color:#046557}.down{color:#993c29}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
td,th{text-align:right;white-space:nowrap;padding:9px 7px;border-bottom:1px solid #dde5e3}th{background:#edf4f2;color:#234849}
td:first-child,th:first-child{text-align:left}details{border-top:1px solid #d5e1dd;padding:10px 0}summary{cursor:pointer;font-weight:600}
summary:hover,a:hover{text-decoration:underline}footer{overflow-wrap:anywhere}footer a{color:#075b56}
@media(max-width:700px){main,header>div{padding:18px 12px}.grid{grid-template-columns:1fr}section{padding:14px}h2{font-size:25px}}
@media print{body{background:white}nav{display:none}section,.card{break-inside:avoid}.scroll{overflow:visible}td,th{font-size:10px;padding:4px}}
"""


def _table(headings, rows):
    def line(tag, entries):
        return '<tr>' + ''.join(f'<{tag}>{escape(str(s))}</{tag}>' for s in entries) + '</tr>'
    return ('<div class="scroll"><table><thead>' + line('th', headings) + '</thead><tbody>'
            + ''.join(line('td', r) for r in rows) + '</tbody></table></div>')


def _num(value, pct=False, signed=False):
    if value is None:
        return '—'
    if signed:
        return f'{100*value:+.2f} pp' if pct else f'{value:+.4f}'
    return f'{value:.2%}' if pct else f'{value:.4f}'


def _card(row, runs):
    phase, metric = row['phase'], row['metric']
    title = f"{phase} · {LABELS[phase]}"
    note = escape(row['note'])
    if row['status'] != 'COMPLETE':
        checks = _table(['Arm','Support','Estimate'], ((k,str(d[phase].get('supported','—'))+'/'+str(d[phase]['n']),
                        _num(d[phase]['value'])) for k,d in runs.items()))
        return f'<article class="card"><b>{title}</b><p>Insufficient data for a matched comparison</p>{note}<p>{escape(runs["full"][phase]["note"])}</p>{checks}</article>'
    pct = metric in PERCENT
    vals = [_num(row[k], pct) for k in ('selected_mean', 'full', 'selected_min', 'selected_max', 'full_control')]
    a, b, lo, hi, control = vals
    distance = _num(row['difference'], pct, True)
    style = 'down' if row['difference'] < 0 else 'up'
    full = runs['full'][phase]
    details = ''
    if row.get('common_n'):
        details = (f"<p>When all arms have a comparison for the same {row['common_n']} groups, "
                   f"the selected and full differences are {row['common_selected_mean']:+.4f} and {row['common_full']:+.4f}. "
                   f"The main figures count unsupported groups as zero difference. Full coverage is {full['supported']}/{row['n']}.</p>")
    if phase == 'P18b':
        details += _table(['Reading','Selected AUC','Full AUC'], ((k.replace('_',' '),
                         _num(fmean(d[phase]['methods'][k] for a,d in runs.items() if a!='full')),_num(v))
                         for k,v in full['methods'].items()))
    if phase == 'P11':
        details += '<p>Form-only top 1 across the two modern fonts is ' + _num(full['shape_top1'], True) + '.</p>'
    if phase == 'P15':
        details += _table(['Category', 'Spans', 'Recall'], ((k.replace('_',' '),full['validation_counts'][k], _num(v, True))
                                                             for k,v in full['recall'].items()))
    if phase == 'P16':
        details += _table(['Language','Queries','MRR','Unseen only'], ((k,v['n'],_num(v['mrr']),_num(v['unseen_mrr']))
                                                                   for k,v in full['languages'].items()))
        details += '<p>Unseen excludes translations whose normalised text also appears in that training arm.</p>'
    if phase == 'P17':
        details += _table(['Cue','Positives','AUC','Length only'], ((k,v['positives'],_num(v['auc']),_num(v['length_auc']))
                                                                  for k,v in full['cues'].items()))
        details += '<p>The cue list was chosen after vocabulary inspection. Small counts make several cue estimates uncertain. AUC measures ranking, not the fraction of meanings recovered.</p>'
    per = _table(['Training arm','Score','Control'], ((k, _num(d[phase]['value'],pct), _num(d[phase]['baseline'],pct)) for k,d in runs.items()))
    return f"""<article class="card"><b>{title}</b>
<div class="fine">{UNITS[metric]} · {row['n']:,} cases</div><div class="value">{a} → {b}</div>
<div class="{style}">{distance} &nbsp;·&nbsp; Full control {control}</div>
<p>{note}</p><details><summary>Samples and controls</summary><p>Sample range {lo} to {hi}</p>{per}{details}</details></article>"""


def _orders(runs):
    obj = runs['full']['P18']
    methods = obj['ablations']
    def row(key):
        values = [d['P18']['ablations'][key]['top1'] for arm,d in runs.items() if arm != 'full']
        r = methods[key]
        return [key.replace('_',' '), _num(fmean(values), True), _num(r['top1'], True), r['fixed'], r['broken']]
    points = _table(['Evidence','Selected','Full','Fixed','Broken'], [row(k) for k in methods if not k.startswith('rendered')])
    proxy = _table(['Evidence','Selected','Full'], [row(k)[:3] for k in methods if k.startswith('rendered')])
    lower, upper = methods['sequence_metadata']['group_bootstrap_95']
    return f"""<h3>What changed the reading?</h3>
<p>Each eligible interior letter was hidden once. Fixed and broken count changes against neighbours alone in the full arm.</p>
{points}<aside>Adding catalogue metadata alone changed accuracy by {_num(methods['sequence_metadata']['equal_group_gain'],True,True)} with equal weight per group. The 95% group bootstrap interval runs from {_num(lower,True,True)} to {_num(upper,True,True)}. This describes {obj['groups']:,} groups.</aside>
<details><summary>Simulated visual evidence</summary><p>Modern printed letters with noisy, partially hidden pixels use the same typeface as their templates. These scores cannot measure recovery from ancient photographs.</p>{proxy}</details>"""


def _images(studies):
    grouped = {}
    for key, runs in studies.items():
        if key.startswith('image-'):
            grouped.setdefault(runs['full']['P18']['shape'], []).append(runs)
    if not grouped:
        return ''
    chunks = ['<section id="images"><h2>Hiragana · damaged images</h2><p>Fixed CNN and NCA 8 → 16, 40% synthetic loss. Only the reference bank changes. Each row averages restoration seeds. Fixed and broken compare full predictions against the damaged input. Pilot and remaining are both validation subsets. The frozen classifier already used all training images.</p>']
    for shape, cases in grouped.items():
        one = cases[0]['full']['P18']
        def method(key):
            records = [d['full']['P18']['ablations'][key] for d in cases]
            selected = [v['P18']['ablations'][key]['top1'] for d in cases for k,v in d.items() if k != 'full']
            def mean(field):
                return fmean(r[field] for r in records)
            return [key.replace('_', ' '), _num(fmean(selected),True), _num(mean('top1'),True),
                    _num(mean('pilot_top1'),True), _num(mean('remaining_top1'),True) if records[0]['remaining_top1'] is not None else '—',
                    f"{mean('fixed'):.1f}",f"{mean('broken'):.1f}"]
        chunks.append(f"<h3>{escape(shape.capitalize())} · {one['n']:,} queries · {len(cases)} seeds</h3>")
        chunks.append(_table(['Policy','Selected','Full','Pilot','Remaining','Fixed','Broken'],[method(k) for k in one['ablations']]))
    return ''.join(chunks)+'</section>'


def _headline(studies):
    runs = studies.get('sicily-greek')
    if not runs or runs['full']['P18']['status'] != 'COMPLETE':
        return ''
    panels = [('sequence','Neighbours'),('sequence_metadata','Neighbours + catalogue'),
              ('hidden_integrated','Neighbours + catalogue + graph')]
    lines = []
    for method, name in panels:
        small = fmean(d['P18']['ablations'][method]['top1'] for k,d in runs.items() if k!='full')
        large = runs['full']['P18']['ablations'][method]['top1']
        lines.append(f'<div class="barlabel">{name}</div>')
        for value, cls, label in ((small,'light','Sample'), (large,'dark','Full')):
            lines.append(f'<div class="bar"><span>{label}</span><div><i class="{cls}" style="width:{value:.5%}"></i></div><strong>{value:.2%}</strong></div>')
    return (f'<section><div class="eyebrow">Greek · {runs["full"]["P18"]["n"]:,} hidden letters</div>'
            '<h2>Which clues help fill a gap?</h2>' + ''.join(lines) +
            '<p class="fine">First-choice accuracy on the same positions. Bars run from 0 to 100%. Catalogue information includes the recorded place, period and material when available. The graph counts signs that appear together in training groups.</p></section>')


def page(state, rows):
    studies = state['studies']
    names = [n for n in studies if not n.startswith('image-')]
    nav = ''.join(f'<a href="#{escape(n)}">{escape(NAMES.get(n,n))}</a>' for n in names)
    images = _images(studies)
    if images:
        nav += '<a href="#images">Image results</a>'
    intro = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>PictoGlyph · Evidence comparison</title>
<style>{CSS}</style></head><body><header><div><div class="kicker">PictoGlyph &nbsp; / &nbsp; P11–P18 &nbsp; / &nbsp; {escape(state['status'])}</div>
<h1>What does more evidence add?</h1><p>Each comparison holds the validation cases fixed. The first score averages {len(state['samples'])} training samples of about {state['fraction']:.0%} each. The second uses every eligible training group for that corpus.</p>
<nav>{nav}</nav></div></header><main>"""
    sections = [intro, _headline(studies)]
    if state['errors']:
        sections.append('<aside>'+escape(str(state['errors']))+'</aside>')
    if not names:
        sections.append('<p>Refresh this page as each corpus finishes.</p>')
    for name in names:
        runs = studies[name]
        f = runs['full']
        count = next(iter(runs.values()))['train']['groups']
        cards = ''.join(_card(r,runs) for r in rows if r['corpus']==name)
        description = 'Cosine differences describe sign-frequency resemblance. Higher means a stronger contrast with the comparison sites or dates. These differences cannot establish where a symbol originated.'
        if name == 'sicily-paired':
            description = 'A small Greek-script transliteration subset with very few groups. These numbers are exploratory.'
        sections.append(f"""<section id="{escape(name)}"><h2>{escape(NAMES.get(name,name))}</h2>
<p class="fine">{count:,} → {f['train']['groups']:,} training groups · {f['validation']['groups']:,} validation groups · {f['validation']['tokens']:,} validation signs</p>
<p>{description}</p><div class="grid">{cards}</div>""")
        if f.get('P18',{}).get('status') == 'COMPLETE' and 'ablations' in f['P18']:
            sections.append(_orders(runs))
        sections.append('</section>')
    sections.append(images)
    sections.append('<footer><h3>Scope and sources</h3><p>Development only. All arms reuse validation evidence. Sample ranges are descriptive. No reserved evaluation or permission changes. CATMuS and the QA library are excluded.</p>')
    for s, meta in state['sources'].items():
        url = 'https://github.com/ISicily/ISicily/tree/'+meta['snapshot'] if s=='sicily' else meta['source']
        credit = escape(meta['credit'])
        sections.append(f'<p><a href="{escape(url)}">{credit}</a></p>')
        if s=='sicily':
            sections.append('<p>Adapted from I.Sicily primary editions and editorial translations by Jonathan Prag and contributing editors, University of Oxford. <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Text was normalised, grouped and scored. No source photographs used for the inscriptions.</p>')
    if 'sicily-greek' in studies and 'P14b' in studies['sicily-greek']['full']:
        sections.append('<p><a href="https://github.com/emeeks/orbis_v2/tree/65881112a6e5246d0bf3a90ac22dad7a2728cc2d">ORBIS v2</a> · Stanford Geospatial Network Model of the Roman World, Walter Scheidel and Elijah Meeks. Direct connections are modelled routes and do not demonstrate actual exchanges.</p>')
    return ''.join(sections)+'</footer></main></body></html>'
