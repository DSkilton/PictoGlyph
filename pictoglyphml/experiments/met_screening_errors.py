"""Read-only visual inspection of errors at the frozen MET screening threshold."""
from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from pathlib import Path
from PIL import Image

from . import met_localisation as localisation
from . import met_screening as screening
from . import research_common as common


def inspect_errors(batch, review, localised, output):
    batch, review, localised, output = map(lambda p: Path(p).resolve(), (batch, review, localised, output))
    summary, rows = localisation.load_batch(batch)
    root = Path(summary['dataset_root']).resolve(strict=True)
    if output.is_relative_to(root):
        raise ValueError('Choose an output directory outside the dataset')
    report = localisation.validate_threshold(batch, review, localised, output)
    reviews = localisation.load_reviews(rows, review)
    if common.sha(review) != report['review_sha256'] or common.sha(batch / 'queue.json') != summary['queue_sha256']:
        raise ValueError('Inputs changed during analysis')
    threshold = report['threshold']
    errors = []
    for index, row in enumerate(rows, 1):
        reviewed = reviews[row['candidate_id']]
        decision = reviewed['decision']
        if decision not in screening.DECISIONS[:2]:
            continue
        actual = decision == 'WRITING_VISIBLE'
        predicted = row['screening_margin'] >= threshold
        if actual == predicted:
            continue
        errors.append(dict(queue_position=index, candidate_id=row['candidate_id'], object_id=row['object_id'], error_type='FN' if actual else 'FP', human_decision=decision, model_decision='WRITING_VISIBLE' if predicted else 'NO_WRITING_VISIBLE', score=row['screening_margin'], threshold=threshold, distance_from_threshold=row['screening_margin'] - threshold, catalogue_hint=row['catalogue_hint'], title=row.get('title', ''), department=row.get('department', ''), local_image_path=row['local_image_path'], image_sha256=row['image_sha256'], notes=reviewed.get('notes', '')))
    counts = Counter(row['error_type'] for row in errors)
    if counts['FN'] != report['siglip']['fn'] or counts['FP'] != report['siglip']['fp']:
        raise ValueError('Error membership does not reproduce validation counts')
    errors.sort(key=lambda r: (r['error_type'], r['score'], r['candidate_id']))
    assets = output / 'images'
    assets.mkdir()
    by_id = {r['candidate_id']: r for r in rows}
    for i, error in enumerate(errors, 1):
        try:
            sha, image = screening.verify_image(root, by_id[error['candidate_id']])
            if sha != error['image_sha256']:
                raise ValueError('Source image checksum mismatch')
            name = f'{i:03d}.png'
            image.save(assets / name, format='PNG')
            error.update(image=f'images/{name}', image_status='VERIFIED_SOURCE_RGB', image_issue='', width=image.width, height=image.height)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            error.update(image='', image_status='UNAVAILABLE', image_issue=str(exc), width='', height='')
    fields = ['queue_position','candidate_id','object_id','error_type','human_decision','model_decision','score','threshold','distance_from_threshold','catalogue_hint','title','department','local_image_path','image_sha256','notes','image','image_status','image_issue','width','height']
    screening.write_csv(output / 'errors.csv', fields, errors)
    (output / 'index.html').write_text(render(errors, report), encoding='utf-8')
    result = dict(status='FROZEN_SCREENING_ERROR_INSPECTION', false_negatives=counts['FN'], false_positives=counts['FP'], verified_images=sum(r['image_status']=='VERIFIED_SOURCE_RGB' for r in errors), review_sha256=report['review_sha256'], queue_sha256=summary['queue_sha256'], frozen_threshold_sha256=report['frozen_threshold_sha256'], training_approved=False, viewer=str(output/'index.html'))
    common.write_json(output/'error_summary.json', result)
    return result


def render(errors, report):
    esc = lambda v: html.escape(str(v), quote=True)
    cards = []
    for row in errors:
        label = 'False negative' if row['error_type']=='FN' else 'False positive'
        image = f'<a href="{esc(row["image"])}" target="_blank" rel="noopener"><img loading="lazy" src="{esc(row["image"])}" alt="Museum object {esc(row["object_id"])}"></a><small>Click image for full resolution · {row["width"]} × {row["height"]}</small>' if row['image'] else f'<p>Image unavailable: {esc(row["image_issue"])}</p>'
        cards.append(f'''<article data-kind="{row['error_type']}"><div class="photo">{image}</div><section><h2>{label} · Image {row['queue_position']}</h2><p>MET object {esc(row['object_id'])} · {esc(row['department'])}</p><h3>{esc(row['title'])}</h3><dl><dt>Human review</dt><dd>{esc(row['human_decision'].replace('_',' ').capitalize())}</dd><dt>Model prediction</dt><dd>{esc(row['model_decision'].replace('_',' ').capitalize())}</dd><dt>Screening margin</dt><dd>{row['score']:.8f}</dd><dt>Frozen threshold</dt><dd>{row['threshold']:.8f}</dd><dt>Distance from threshold</dt><dd>{row['distance_from_threshold']:+.8f}</dd><dt>Catalogue hint</dt><dd>{'Present' if row['catalogue_hint'] else 'Absent'}</dd><dt>Original review notes</dt><dd>{esc(row['notes'] or 'None')}</dd></dl><details><summary>Source evidence</summary><p>{esc(row['local_image_path'])}</p><p>SHA-256: {esc(row['image_sha256'])}</p></details></section></article>''')
    return '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PictoGlyph · Screening errors</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f1f3f1;color:#283c40;font:16px system-ui,sans-serif}main{max-width:1400px;margin:auto;padding:20px}header,article{background:white;border:1px solid #d9e1dd;border-radius:8px;padding:20px;margin-bottom:16px}header{position:sticky;top:0;z-index:1}h1{font-size:24px;margin:0 0 10px}h2{font-size:20px;margin:0 0 8px}h3{font-size:16px}p{line-height:1.5}button,a{font:inherit;color:#346d63}button{padding:9px 14px;border:1px solid #8d9e99;background:white;border-radius:4px;cursor:pointer}button[aria-pressed=true]{background:#346d63;color:white}article{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:24px}article[hidden]{display:none}img{max-width:100%;max-height:75vh;object-fit:contain;display:block;margin:auto}small{display:block;color:#52686e;text-align:center;margin-top:8px}dl{display:grid;grid-template-columns:1fr 1fr;gap:10px}dt{color:#52686e}dd{margin:0;overflow-wrap:anywhere}details{overflow-wrap:anywhere}nav{display:flex;flex-wrap:wrap;gap:8px;align-items:center}@media(max-width:800px){article{grid-template-columns:1fr}header{position:static}}
    </style></head><body><main><header><h1>PictoGlyph · Screening errors</h1><p>Post-validation inspection only. Frozen decisions and scores are unchanged. Scores are margins, not probabilities. Images are for local research; no redistribution or training approval is implied.</p><nav><button data-filter="all" aria-pressed="true">All (''' + str(len(errors)) + ''')</button><button data-filter="FN" aria-pressed="false">False negatives (''' + str(report['siglip']['fn']) + ''')</button><button data-filter="FP" aria-pressed="false">False positives (''' + str(report['siglip']['fp']) + ''')</button><a href="errors.csv">Error records CSV</a></nav></header>''' + ''.join(cards) + '''</main><script>document.querySelectorAll('button[data-filter]').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('button[data-filter]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));document.querySelectorAll('article').forEach(x=>x.hidden=b.dataset.filter!=='all'&&x.dataset.kind!==b.dataset.filter)}));</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('batch', 'review', 'localisation', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(inspect_errors(args.batch, args.review, args.localisation, args.output), indent=2))


if __name__ == '__main__':
    main()
