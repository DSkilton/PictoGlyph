"""Small, post-scoring review of changes that helped or hurt a transcription."""
from html import escape
import json


def select(stage):
    groups = {}
    with (stage/'groups.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            info = json.loads(line)
            if info['split'] == 'validation':
                groups[info['group']] = info
    picked = {}
    with (stage/'readings.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            gold = row['recorded']
            options = [row['switches'][0], row['switches'][7], row['ranked'][0]['sign']]
            for i,method in enumerate(('Catalogue','Learned blend')):
                before, after = options[i:i+2]
                if (before == gold) == (after == gold):
                    continue
                label = method + (' fixed a reading' if after == gold else ' broke a reading')
                if label not in picked:
                    info = groups[row['group']]
                    picked[label] = dict(row, editors=info.get('editors',[]), source=info.get('source',''))
            if len(picked) == 4:
                break
    return picked


def render(examples):
    if not examples:
        return ''
    result = ['<h3>Follow a decision</h3><p>First available examples of each outcome, chosen after scoring. Expand a row to compare the votes. Each specialist uses the visible neighbours.</p>']
    for label, item in examples.items():
        a,b = item['visible']
        vote = item['experts']
        context = []
        for field,value in item['context']:
            if field=='period':
                value = f'{value*200} to {value*200+199} (year bin)'
            context.append(f'{field} {value}')
        meta = ', '.join(context) or 'No supported fields'
        ranked = ' · '.join(f"{r['sign']} ({r['mixture_score']:.4f})" for r in item['ranked'])
        source = ' · '.join([item['source_id'],*item['editors'],item['source']])
        result.append(f'<details><summary>{escape(label)} &nbsp; <b>{escape(a)} □ {escape(b)}</b></summary>')
        result.append(f"<p>{escape(source)}<br>{escape(meta)}<br>Recorded sign &nbsp; <b>{escape(item['recorded'])}</b></p>")
        result.append('<p>Each contribution is the expert’s score for a sign multiplied by its weight. Add down a sign column to get its mixture score.</p>')
        columns = ''.join(f"<th>For {escape(c['sign'])}</th>" for c in item['ranked'])
        result.append(f'<div><table><tr><th>Expert</th><th>First choice</th><th>Weight in blend</th>{columns}</tr>')
        for i,(expert,d) in enumerate(vote.items()):
            cells = ''.join(f"<td>{c['contributions'][i]:.4f}</td>" for c in item['ranked'])
            result.append(f"<tr><td>{escape(expert)}</td><td>{escape(d['pick'])}</td><td>{d['weight']:.1%}</td>{cells}</tr>")
        result.append('</table></div><p>Ranked suggestions &nbsp; '+escape(ranked)+'</p></details>')
    return ''.join(result)
