"""Compare the same questions under all four training budgets."""
import csv
from html import escape
from statistics import fmean

from ..pg_extended_research.common import json_write
from .examples import render

TITLES = {'P19':'Catalogue fields vs neighbours', 'P20':'Learned blend vs catalogue',
          'P21':'Adaptive image votes vs integrated', 'P22':'Repaired and gapped vs repaired',
          'P23':'Topic specialists vs fixed blend', 'P24':'Place and time vs time alone',
          'P25':'Linked vs matched sites', 'P26':'Top three vs neighbour top three'}
COLUMNS = ['dataset','phase','metric','status','n','selected_mean','full','full_minus_selected',
           'selected_control','full_control','selected_gain','full_gain','common_groups','common_selected','common_full']
BUDGETS = ('selected-17','selected-42','selected-73','full')


def compare(name, runs):
    if set(runs) != set(BUDGETS):
        raise ValueError('Need three selected budgets and full')
    phases = set(runs['full']).intersection(TITLES)
    if any(set(r).intersection(TITLES) != phases or r['validation'] != runs['full']['validation'] for r in runs.values()):
        raise ValueError('Unmatched phases or validation groups')
    for phase in sorted(phases):
        panel = [runs[b][phase] for b in BUDGETS]
        full = panel[-1]
        row = dict(dataset=name, phase=phase, metric=full['metric'], n=full['n'])
        if any(r['status'] != 'COMPLETE' for r in panel):
            yield dict(row,status='BLOCKED_DATA')
            continue
        if len({(d['validation_keys_sha256'],d['n'],d['metric'],tuple(sorted(d.get('cues',{})))) for d in panel}) != 1:
            raise ValueError(f'{name} {phase} needs identical questions and metrics')
        mean = fmean(d['value'] for d in panel[:-1])
        base = fmean(d['baseline'] for d in panel[:-1])
        row.update(status='COMPLETE',selected_mean=mean,full=full['value'],full_minus_selected=full['value']-mean,
                   selected_control=base,full_control=full['baseline'],selected_gain=mean-base,full_gain=full['value']-full['baseline'])
        if 'gains' in full:
            common = sorted(set.intersection(*(set(d['gains']) for d in panel)))
            row['common_groups'] = len(common)
            if len(common) >= 2:
                row['common_selected'] = fmean(d['gains'][g] for d in panel[:-1] for g in common)
                row['common_full'] = fmean(full['gains'][g] for g in common)
        yield row


def _csv(path, columns, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _table(head, body):
    header = ''.join(f'<th>{escape(x)}</th>' for x in head)
    rows = ''.join('<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in body)
    return f'<div><table><thead><tr>{header}</tr></thead><tbody>{rows}</tbody></table></div>'


def _fmt(x, metric, delta=False):
    if x is None:
        return '—'
    if 'top' in metric:
        return f'{x*100:+.2f} pp' if delta else f'{x:.2%}'
    return f'{x:+.4f}' if delta else f'{x:.4f}'


def _details(d):
    html = []
    def add(title, head, rows, note):
        html.extend([f'<h3>{title}</h3>',_table(head,rows),f'<p>{escape(note)}</p>'])
    if 'fields' in d.get('P19',{}):
        r = d['P19']
        add('Which inputs changed the reading?', ['Input','Available','Fixed alone','Broken alone','Share of catalogue gain','Share with graph'],
            [(k,r['available'].get(k,'—'),v['added_alone']['fixed'],v['added_alone']['broken'],
              f"{r['fields'][k]['mean_pp']:+.3f} pp" if k in r['fields'] else '—',f"{v['mean_pp']:+.3f} pp")
             for k,v in r['with_graph'].items()],
            'Fixed and broken count changes from the neighbours alone. The last two columns share the net change in top-1 accuracy across all orders of adding the fields. The graph encodes sign co-occurrence. These effects describe model decisions.')
    if 'experts' in d.get('P20',{}):
        r = d['P20']
        gate = r['ablations']['gate']
        add('Where do the experts disagree?', ['Expert','Mean weight','Only correct vote'],
            [(key,f'{weight:.1%}',r['unique_correct'][key]) for key,weight in zip(r['experts'],r['mean_weights'])],
            f"The gate fixed {gate['fixed']} and broke {gate['broken']} catalogue decisions. At least one expert was right in {r['oracle_top1']:.2%} of cases. Choosing that expert requires knowing the answer.")
        p = d['P26']
        add('Review workload', ['Group','Readings','Top 1','Errors'],
            [(k,p[k]['n'],_fmt(p[k]['top1'],'top1'),p[k]['mistakes']) for k in ('agreement','conflict','suggested','review')],
            'Any disagreement or a mixture score below 0.5 triggers review. Scores are uncalibrated. The suggested and review rows partition the same cases as the first two rows.')
        html.append(render(p.get('examples',{})))
    if 'by_shape' in d.get('P21',{}):
        r = d['P21']
        add('Known synthetic damage at 40%', ['Shape','Integrated','Constant','Agreement','Shape alone','Adaptive'],
            [[shape]+[f"{m[k]['top1']:.2%}" for k in ('integrated','constant_gate','agreement_gate','shape_gate','adaptive_gate')]
             for shape,m in r['by_shape'].items()],r['note'])
    if 'methods' in d.get('P22',{}):
        r = d['P22']
        add('English cues in translations', ['Cue','Gapped','Repaired','75/25','Routed','Intact','Route'],
            [(k,*(f"{c['auc'][v]:.4f}" for v in ('damaged','sequence','sequence75_damaged25')),
              _fmt(d['P23'].get('cues',{}).get(k,{}).get('auc',{}).get('routed'),'auc'),f"{c['auc']['clean']:.4f}", 'specialist' if d['P23'].get('routes',{}).get(k,{}).get('choice')=='specialists' else 'retrieval') for k,c in r['cues'].items()],
            'AUC measures ranking for editorial word families. The intact reading is a reference. This blend has already been explored on the same validation set.')
        for key in ('P22','P23'):
            interval = d[key].get('paired_group_delta',{}).get('ci95')
            if interval:
                html.append(f'<p>{key} paired group bootstrap 95% interval for the AUC change &nbsp; {interval[0]:+.4f} to {interval[1]:+.4f}</p>')
    if 'layers' in d.get('P25',{}):
        r = d['P25']
        add('Historical comparisons', ['Contrast','Supported','Eligible','Cosine gain'],
            [(k,v['supported'],v['n'],_fmt(v['value'],'cosine',True)) for k,v in [('Place and time',d['P24']),*r['layers'].items(),('Available links',r)]],
            r['note']+f" Both layers were present for {r['both_layers']} groups.")
    return ''.join(html)


def _html(state, rows):
    output = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PictoGlyph · Evidence fusion</title>
<style>
body{background:#f3f6f3;color:#15332f;margin:auto;max-width:1010px;padding:4vw;font:16px/1.5 system-ui}
header{background:#103e37;color:white;border-radius:16px;padding:25px}header span{color:#9ae0bc;letter-spacing:.12em}
h1{margin:.25em 0;font-size:clamp(24px,4vw,40px)}h2{margin:.4em 0}section{margin:20px 0;padding:20px;background:white;border:1px solid #d7e6dc;border-radius:14px}
div{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:9px;border-bottom:1px solid #d9e4dd}td:first-child,th:first-child{text-align:left}th{color:#225a4a;background:#edf7f0}
summary{cursor:pointer;color:#006548;font-weight:650;padding-top:14px}p{max-width:85ch;overflow-wrap:anywhere}details details{padding:0 12px 10px;background:#f2f7f3;border-left:3px solid #69a88c;margin-bottom:5px}details b{font-size:1.16em}footer{font-size:14px;overflow-wrap:anywhere}</style>
<header><span>PICTOGLYPH &nbsp; / &nbsp; P19–P26</span><h1>When does combining evidence help?</h1>''',
              f"{escape(state['mode'].upper())} · {escape(state['status'])} · Development validation only</header>",
              '<p>Selected averages three draws of 25% of training groups. Full uses all eligible training groups. Each row uses the same validation cases across budgets. The gain compares the full method with its full control. A dash marks an unavailable comparison.</p>']
    if state.get('error'):
        output.append('<p>'+escape(state['error'])+'</p>')
    if state.get('worker'):
        output.append('<p>GPU Queue job '+escape(str(state['worker']['job']))+' · '+escape(state['worker']['name'])+'</p>')
    for name, runs in state['studies'].items():
        if set(runs) != set(BUDGETS):
            continue
        records = [r for r in rows if r['dataset']==name]
        full = runs['full']
        output.append(f"<section><h2>{escape(name)}</h2>Training groups &nbsp; {runs['selected-17']['train']['groups']:,} selected &nbsp; / &nbsp; {full['train']['groups']:,} full")
        output.append(_table(['Experiment','Cases','Selected','Full','Full control','Gain'],
            [[r['phase']+' · '+TITLES[r['phase']],f"{r['n']:,}"]+[_fmt(r.get(k),r['metric'],k=='full_gain') for k in ('selected_mean','full','full_control','full_gain')] for r in records]))
        for r in records:
            if r['phase']=='P21' and r['status']=='COMPLETE':
                output.append('<p>Training budgets change the reference bank. The CNN and the NCA stay frozen. Each image contributes 15 decisions and the adaptive gate trains on other validation manuscripts only.</p>')
            if r['phase']=='P19' and r['status']=='COMPLETE':
                d = full['P19']['ablations']['catalogue']
                output.append(f"<p>Catalogue fields changed {d['changed']:,} first choices, fixing {d['fixed']:,} and breaking {d['broken']:,}. Any other changes swapped one incorrect sign for another.</p>")
            if r['status']!='COMPLETE':
                blocked = [b for b in BUDGETS if runs[b][r['phase']]['status']!='COMPLETE']
                failure = runs[blocked[0]][r['phase']]
                output.append('<p>'+escape(r['phase']+' unavailable for '+', '.join(blocked)+'. '+failure.get('reason',failure.get('note','')) )+'</p>')
            if r.get('common_groups',0)>=2:
                output.append(f"<p>{r['phase']} counts unmatched cases as zero gain. Across the {r['common_groups']} groups matched in every arm, cosine gain was {r['common_selected']:+.4f} selected and {r['common_full']:+.4f} full.</p>")
        output.append('<details open><summary>Full training results and controls</summary>'+_details(full)+'</details></section>')
    output.append('<footer>Selected draws overlap. These comparisons assess performance on known scripts. They do not establish an origin, a trading relationship or a decipherment.')
    for source in state['sources'].values():
        output.append('<p>'+escape(' · '.join(str(source[k]) for k in ('credit','source','licence') if k in source))+'</p>')
    return ''.join(output)+'</footer></html>'


def write(out, state):
    rows, arms = [], []
    for name, runs in state['studies'].items():
        if set(runs) == set(BUDGETS):
            rows.extend(compare(name,runs))
        for arm,data in runs.items():
            for phase in sorted(set(data).intersection(TITLES)):
                r = data[phase]
                arms.append(dict(dataset=name,arm=arm,train_groups=data['train']['groups'],phase=phase,
                                 **{k:r.get(k) for k in ('status','metric','n','supported','value','baseline','validation_keys_sha256','note','reason')}))
    json_write(out/'summary.json', dict(state,comparisons=rows))
    _csv(out/'summary.csv',COLUMNS,rows)
    if arms:
        _csv(out/'runs.csv',list(arms[0]),arms)
    tmp = out/'index.tmp'
    tmp.write_text(_html(state,rows),encoding='utf8')
    tmp.replace(out/'index.html')
