"""Offline evidence views generated from the saved model outputs."""
import base64
from html import escape
from io import BytesIO
import json

import numpy as np
from PIL import Image


STYLE = """
*{box-sizing:border-box}body{margin:auto;max-width:67rem;padding:clamp(.9rem,4vw,3rem);background:#f4f5ef;
color:#183b34;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
h1,h2{font:normal clamp(1.6rem,5vw,2.5rem)/1.15 Georgia,serif;margin:.45em 0}h2{font-size:1.5rem}
small,summary,a{color:#116352}summary{cursor:pointer;padding:.6rem 0}p{max-width:70ch}
.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(100%,18rem),1fr))}
.cards{grid-template-columns:repeat(auto-fit,minmax(min(100%,13rem),1fr))}
article{background:white;border:1px solid #d5ded7;padding:12px;border-radius:12px}
img{width:88px;height:88px;border-radius:5px;image-rendering:pixelated;float:left;margin:0 10px 8px 0}
details{clear:both}strong{font-size:1.12rem}table{border-collapse:collapse;width:100%;font-size:.86rem}
th,td{text-align:right;padding:5px 2px;border-bottom:1px solid #e5e8db}th:first-child{text-align:left}
thead th{font-size:1.1rem}tbody tr:last-child{background:#dcefe5;font-weight:bold}
"""
PARTS = [('Training prior', 'log_prior'), ('Pixels', 'image_vote'), ('Neighbours', 'neighbour_vote'),
         ('Period', 'period_vote'), ('Locality', 'locality_vote'), ('Material', 'material_vote')]


def _pattern(centre):
    pixels = centre.reshape(16, 16)
    scale = max(float(np.abs(pixels).max()), 1e-12)
    stream = BytesIO()
    Image.fromarray(np.rint(127.5 * (1 - pixels/scale)).astype('uint8')).save(stream, format='PNG')
    return base64.b64encode(stream.getvalue()).decode('ascii')


def _families(stage):
    panels = [('sicily-greek-clusters', 'Greek · damaged modern print'),
              ('hiragana-clusters', 'Hiragana · manuscript crops')]
    html = []
    for name, title in panels:
        archive = stage / f'{name}.npz'
        if not archive.is_file():
            continue
        with np.load(archive, allow_pickle=False) as data:
            centres = data['centres']
            counts = np.bincount(data['train_cluster'], minlength=len(centres))
        families = json.loads((stage/f'{name}-families.json').read_text(encoding='utf-8'))
        if sorted(r['cluster'] for r in families) != list(range(len(centres))):
            raise ValueError('Inconsistent family identifiers')
        html.append(f'<h2>{title}</h2><p>{len(centres)} families · {counts.sum():,} training examples</p><div class="grid cards">')
        for family in sorted(families, key=lambda r: -r['n']):
            k, n = int(family['cluster']), int(family['n'])
            labels = sorted(family['labels'].items(), key=lambda pair: (-pair[1], pair[0]))
            if n != counts[k] or sum(family['labels'].values()) != n:
                raise ValueError('Inconsistent training counts')
            summary = ' · '.join(f'{escape(key)} × {int(value):,}' for key, value in labels[:3])
            html.append(f'<article><img alt="Pattern for cluster {k}" src="data:image/png;base64,{_pattern(centres[k])}">'
                        f'<small>Family {k}</small><br><strong>{n:,} crops</strong><br>{int(family["groups"])} groups'
                        f'<details><summary>{summary}</summary>Most frequent labels · {len(labels)} distinct in total.'
                        '<p>Example training IDs<br>' + '<br>'.join(map(escape, family['examples'])) + '</p></details></article>')
        html.append('</div>')
    if not html:
        return ''
    return ('<p>Each tile shows a normalised 16 × 16 average pattern from training. Darker cells indicate more ink. '
            'The labels were counted after clustering. Expand the leading counts for example IDs. A repeated label '
            'suggests possible variants, but damage and typeface can also explain the differences.</p>' + ''.join(html))


def _decisions(stage):
    path = stage / 'sicily-greek-recovery.npz'
    if not path.is_file():
        return ''
    keys = ['ids', 'truth', 'classes', 'adjacent', 'combined', 'image_neighbours', 'combined_credit',
            'image_neighbours_credit', 'total'] + [name for _, name in PARTS]
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in keys}
    if not np.allclose(sum(data[k] for _, k in PARTS), data['total'], atol=1e-5):
        raise ValueError('Candidate scores disagree with their votes')
    before, after = data['image_neighbours_credit'], data['combined_credit']
    delta = after - before
    sets = [('Improved', delta > 0), ('Worse', delta < 0), ('Tied', delta == 0)]
    html = [f'<p>Damaged printed Greek · {len(delta):,} queries. Adding the catalogue changed top-1 credit '
            f'from <b>{before.mean():.2%}</b> to <b>{after.mean():.2%}</b> compared with pixels and neighbours.</p>',
            '<p>' + ' · '.join(f'<b>{name}</b> {mask.sum():,}' for name, mask in sets) + '</p>',
            '<p>Tied means equal credit, including two misses. Each section shows the first three available cases '
            'in saved order. Columns rank the combined choices. Compare votes across letters in each row. '
            'A larger value favours that letter. Totals use unrounded scores. These scores are not probabilities.</p>']
    classes = data['classes']
    for label, mask in sets:
        if not mask.any():
            continue
        html.append(f'<h2>{label}</h2><div class="grid">')
        for i in np.flatnonzero(mask)[:3]:
            target = data['truth'][i]
            truth = escape(classes[target]) if target >= 0 else 'outside training vocabulary'
            left, right = map(escape, data['adjacent'][i])
            prior = escape(classes[data['image_neighbours'][i, 0]])
            leaders = ''.join(f'<th>{escape(classes[k])}</th>' for k in data['combined'][i])
            html.append(f'<article><small>{escape(data["ids"][i])}</small><br><strong>{left} _ {right}</strong> · expected {truth}'
                        f'<br>Before {prior} · credit {before[i]:.2f} → {after[i]:.2f}'
                        f'<table><thead><tr><th>Ranked</th>{leaders}</tr></thead><tbody>')
            for field, key in PARTS + [('Total', 'total')]:
                cells = ''.join(f'<td>{v:+.3f}</td>' for v in data[key][i])
                html.append(f'<tr><th>{field}</th>{cells}</tr>')
            html.append('</tbody></table></article>')
        html.append('</div>')
    return ''.join(html)


def write(phase, stage):
    if phase not in ('P46', 'P50'):
        return
    title, render = ('Visual families', _families) if phase == 'P46' else ('What changed the reading?', _decisions)
    content = render(stage)
    if content:
        (stage/'evidence.html').write_text(
            '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>PictoGlyph · {phase}</title><style>{STYLE}</style></head><body><main><small>PICTOGLYPH · {phase} · LOCAL REVIEW</small>'
            f'<h1>{title}</h1>{content}</main></body></html>', encoding='utf-8')
