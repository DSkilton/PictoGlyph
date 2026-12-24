"""Render a self-contained local review. All dynamic text is escaped."""
import csv
from html import escape
import json

from ..pg_extended_research.common import json_write

TITLES = {'sicily-greek': 'I.Sicily · Greek inscriptions', 'sicily-paired': 'I.Sicily · Paired transliterations',
          'greek-latin': 'Greek and Latin · Structural parallels', 'lire': 'LiRE · Latin transcriptions',
          'hiragana': 'Hiragana · Catalogue editions'}

STYLE = """
*{box-sizing:border-box} body{background:#f3f5f0;margin:0;color:#162f30;font:16px/1.55 system-ui,sans-serif}
main{max-width:1080px;margin:auto;padding:24px 4%} header{background:#103737;color:white;border-radius:18px;padding:28px}
h1,h2,h3,p{margin:.4em 0} h1{font:normal clamp(1.9em,5vw,3em) Georgia,serif;line-height:1.12}
h2{font:normal 1.75em Georgia,serif} small{letter-spacing:.05em;font-weight:700}
header small{color:#96e1bf}section{background:white;border:1px solid #dfe6df;border-radius:16px;padding:22px;margin-top:18px}
.scroll{overflow:auto} table{width:100%;border-collapse:collapse;font-size:.95em;margin:12px 0;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #dde5e3;padding:10px 8px}th{color:#57706a;font-size:.8em}
td:first-child,th:first-child{text-align:left}td:nth-child(2){font-weight:650}a,summary{color:#006651}
details{padding:8px 0}summary{cursor:pointer;font-weight:600}.note{color:#49625e;font-size:.92em}
.error{color:#942e08} .label{background:#e3f4ea;color:#075849;font-weight:650;padding:.25em .55em;border-radius:4px}
.example{border-left:4px solid #cf8a31;padding:10px 16px;background:#fcf7ee;margin-top:10px}
pre{overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px} .glyph{font:1.65em Georgia,serif;letter-spacing:.08em}
nav{padding:12px 0}nav a{display:inline-block;margin:3px 14px 3px 0}
.trial{background:#f4f8f6;margin:18px 0;padding:16px;border-radius:9px}
.bar{display:grid;grid-template-columns:minmax(92px,1.2fr) 3fr 64px;gap:8px;align-items:center;margin:9px 0;font-size:.9em}
.track{height:13px;background:#dbe5e1;border-radius:3px;overflow:hidden}.track div{height:100%}.bar b{text-align:right;font-variant-numeric:tabular-nums}
@media(max-width:550px){main{padding:12px}section,header{padding:15px}td,th{padding:7px 5px}body{font-size:15px}}
"""


def _scores(run):
    for phase in ('P6', 'P7'):
        for t in run.get(phase, {}).get('tasks', []):
            if 'metric' in t:
                title = {'date': 'Years outside date interval ↓', 'region': 'Recorded place · top 1'}.get(t.get('relation'), 'Hidden sign type · MRR')
                unit = {'date': 'years', 'region': 'fraction'}.get(t.get('relation'), 'score')
                yield phase, title, unit, t['model'], t['prior'], t['shuffled'], t['validation_groups'], 'groups'
    for key, name in [('next', 'Next letter'), ('missing', 'Missing letter')]:
        task = run.get('P8', {}).get(key, {})
        for scores, label in [(task, name), (task.get('unseen_segments', {}), name + ' · unseen segments')]:
            if 'observed' in scores:
                yield 'P8', label, 'fraction', scores['observed']['top1'], scores['unigram']['top1'], scores['shuffle']['top1'], scores['observed']['n'], 'positions'
    ctx = run.get('P8', {}).get('metadata', {})
    if ctx.get('positions'):
        yield 'P8', 'Missing letter · known context', 'fraction', ctx['known']['top1'], ctx['absent_top1'], ctx['shuffled']['top1'], ctx['positions'], 'positions'
        for key in ('region', 'period', 'material'):
            if ctx[key]['coverage']:
                yield 'P8', 'Neighbours + ' + key, 'fraction', ctx[key]['top1'], ctx['absent_top1'], None, ctx['positions'], 'positions'
        if ctx['unseen_positions']:
            yield 'P8', 'Known context · unseen segments', 'fraction', ctx['known']['unseen_top1'], ctx['unseen_absent_top1'], ctx['shuffled']['unseen_top1'], ctx['unseen_positions'], 'positions'
    t = run.get('P9', {})
    if 'replication' in t:
        yield 'P9', 'Changes with same direction', 'fraction', t['replication'], None, t['shuffled'], t['signs'], 'signs'
    if 'training_editions' in t:
        yield 'P9', 'Transliteration · top 1', 'fraction', t['top1'], t['prior_top1'], t['shuffled_top1'], t['positions'], 'positions'
    if 'checked' in t:
        yield 'P9', 'Neighbour retained at rank 1', 'fraction', t['repeated_top1'], t['random_top1'], None, t['checked'], 'pairs'
    t = run.get('P10', {})
    if t.get('answered'):
        yield 'P10', 'Suggested letters · top 1', 'fraction', t['selective_top1'], None, None, t['answered'], 'suggestions'
    e = t.get('expansions', {})
    if e.get('n'):
        yield 'P10', 'Abbreviation reading · top 1', 'fraction', e['top1'], e['context_free'], e['shuffled_context'], e['n'], 'readings'


def _number(value, unit):
    if value is None:
        return '—'
    return {'years': f'{value:.1f}', 'score': f'{value:.3f}', 'fraction': f'{value:.2%}'}[unit]


def _example(path):
    if not path.is_file():
        return ''
    with path.open(encoding='utf8') as stream:
        records = [json.loads(line) for line in stream]
    if not records:
        return ''
    result = ['<details><summary>Inspect masked letters and competing evidence</summary>']
    for item in records[:6]:
        ref = item['query']
        values = ' &nbsp; '.join(f"{escape(c['sign'])} {c['probability']:.1%}" for c in item['candidates'])
        title = escape(ref.get('sequence_id', ref['group']))
        result.append(f'<div class="example"><small>{title} · {escape(item["decision"]).upper()}</small>'
                      f'<p class="glyph">{escape(item["left"])} □ {escape(item["right"])}</p>{values}'
                      f'<details><summary>Reveal held-out letter and witnesses</summary><b>{escape(item["held_out"])}</b>'
                      f'<pre>{escape(json.dumps(item["candidates"], indent=2, ensure_ascii=False))}</pre></details></div>')
    return ''.join(result) + '</details>'


def _effect(context):
    if not context.get('positions'):
        return ''
    difference = context['known']['top1'] - context['absent_top1']
    result = [f'<div class="trial"><h3>Does known context help recover a letter?</h3>'
              f'<p><b>{100*difference:+.2f} percentage points</b> across {context["positions"]:,} positions '
              f'in {context["groups"]:,} held-out groups.</p>']
    for label, value, colour in [('Neighbours alone', context['absent_top1'], '#52737c'),
                                 ('With context', context['known']['top1'], '#007252'),
                                 ('Shuffled context', context['shuffled']['top1'], '#aa6721')]:
        result.append(f'<div class="bar">{label}<div class="track"><div style="width:{value:.3%};background:{colour}"></div></div>'
                      f'<b>{value:.2%}</b></div>')
    result.append('<p class="note">All bars use the same 0–100% scale. Each prediction has both adjacent letters. '
                  'Context uses available period, place and material.</p></div>')
    return ''.join(result)


def _section(output, name, study, writer):
    result = [f'<section id="{name}"><h2>{TITLES[name]}</h2>']
    for side, data in study.get('P5', {}).get('coverage', {}).items():
        result.append(f'<p><b>{side.title()}</b> · {data["groups"]:,} groups · {data["tokens"]:,} signs · '
                      f'{data["dated"]:,} dated · {data["placed"]:,} with place</p>')
    result.append(_effect(study.get('P8', {}).get('metadata', {})))
    result.append('<div class="scroll"><table><thead><tr><th>Experiment</th><th>Model</th><th>Baseline</th><th>Shuffled</th><th>Held out</th></tr></thead><tbody>')
    for phase, task, unit, model, baseline, shuffle, n, what in _scores(study):
        writer.writerow((name, phase, task, unit, model, baseline, shuffle, n, what))
        numbers = ''.join(f'<td>{_number(x, unit)}</td>' for x in (model, baseline, shuffle))
        result.append(f'<tr><td>{phase} · {task}</td>{numbers}<td>{n:,} {what}</td></tr>')
    result.append('</tbody></table></div>')
    if 'metadata' in study.get('P8', {}):
        result.append('<p class="note">The known-context comparison adds catalogue metadata to the two neighbouring letters. Its baseline uses the neighbours alone.</p>')
    if 'coverage' in study.get('P10', {}):
        result.append(f'<p><span class="label">P10</span> Suggested a letter for {study["P10"]["coverage"]:.2%} of masked positions. '
                      'The remaining queries were left for review.</p>')
    p9 = study.get('P9', {})
    if p9.get('note'):
        result.append(f'<p class="note">{escape(p9["note"])}</p>')
    if 'expansions' in study.get('P10', {}):
        result.append('<p class="note">Editorial expansions use known context. The baseline uses the abbreviation alone. '
                      'Each transcription can contribute several positions or readings.</p>')
    for key, detail in study.items():
        if not key.startswith('P'):
            continue
        for part in [detail, *detail.get('tasks', [])]:
            if 'reason' in part:
                message = ' · '.join((key, part.get('relation', ''), part['reason'])).replace(' ·  · ', ' · ')
                result.append(f'<p class="note">{escape(message)}</p>')
    result.append(_example(output / name / 'hypotheses.jsonl'))
    result.append('<details><summary>Methods, coverage and detailed scores</summary><pre>' +
                  escape(json.dumps(study, ensure_ascii=False, indent=2)) + '</pre></details></section>')
    return ''.join(result)


def write(output, state):
    json_write(output / 'summary.json', state)
    nav = ''.join(f'<a href="#{k}">{TITLES[k]}</a>' for k in state['runs'])
    sections = []
    with (output / 'summary.csv.tmp').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(('corpus', 'phase', 'measure', 'unit', 'model', 'baseline', 'shuffled', 'n', 'unit_of_observation'))
        for name, data in state['runs'].items():
            sections.append(_section(output, name, data, writer))
    (output / 'summary.csv.tmp').replace(output / 'summary.csv')
    errors = ''.join(f'<p class="error">{escape(name)} · {escape(error)}</p>' for name, error in state['errors'].items())
    credit = escape(json.dumps(state['sources'], ensure_ascii=False, indent=2))
    page = f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>PictoGlyph | Contextual experiments</title><style>{STYLE}</style><main>
    <header><small>PICTOGLYPH &nbsp; / &nbsp; P5–P10 &nbsp; / &nbsp; {state['status']}</small>
    <h1>What can context tell us?</h1><p>Development data · seed {state['seed']} · reserved tests excluded</p></header>
    <nav>{nav}</nav>{errors}
    <p>Each validation group stays outside training. Scores describe recorded contexts and edited texts.
    A catalogue place or date cannot establish where or when a sign originated.</p>
    <p class="note">Higher is better except for years outside the recorded interval. MRR rewards placing the answer higher.
    Baselines use training frequency, majority place or median date. Shuffled controls break links or order.
    The unseen rows exclude entire segments repeated from training. A dash means no comparison applies.</p>
    {''.join(sections)}
    <section><h2>Evidence and scope</h2><p>Local research only. Greek text is normalised to letters and split at editorial boundaries.
    Editorial dating may itself rely on letter forms or textual evidence. Temporal differences can reflect place, genre or editorial practice.
    No automatic decipherment, proof of descent or production approval.</p>
    <details><summary>Attribution and source fingerprints</summary><pre>{credit}</pre></details></section></main></html>"""
    tmp = output / 'index.html.tmp'
    tmp.write_text(page, encoding='utf8')
    tmp.replace(output / 'index.html')
