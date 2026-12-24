"""Local CATMuS review preparation. This module never grants approval."""
import json
import re
from base64 import b64encode
from collections import Counter
from html import escape
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from ...pg_extended_research.common import csv_write, read_csv, safe_image, verify
from ...pg_multimodal_lab.phase2.datasets import line_features, validate_catmus_development
from .. import catmus_review


def _rank(staged, rows):
    features = np.stack([line_features(safe_image(staged, r))[0] for r in rows])
    features -= features.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(features, axis=1)
    features /= np.maximum(norms[:, None], 1e-8)
    train, val = ([i for i, r in enumerate(rows) if r['partition'] == split and norms[i] > 1e-8]
                  for split in ('train', 'validation'))
    pairs = []
    if train and val:
        bank = features[train].T
        for start in range(0, len(val), 128):
            block = val[start:start + 128]
            for i, scores in zip(block, features[block] @ bank):
                j = int(scores.argmax())
                pairs.append((float(scores[j]), i, train[j]))
    return [dict(rank=k, centered_ink_cosine=f'{score:.6f}', validation_id=rows[i]['id'],
                 train_id=rows[j]['id'], validation_group=rows[i]['group'], train_group=rows[j]['group'])
            for k, (score, i, j) in enumerate(sorted(pairs, reverse=True)[:25], 1)]


def prepare(context: Path) -> dict:
    context = context.resolve(strict=True)
    staged = context / 'catmus-staged-v2'
    review = context / 'catmus-review-v2'
    prior = json.loads((context / 'catmus-review/audit.json').read_text())
    specs = {k: prior[k] for k in ('protected', 'protected_jsonl', 'inventory', 'inventory_sha256')}
    if not specs['protected'] or not specs['protected_jsonl'] or prior['reserved_test_evaluated'] is not False:
        raise ValueError('Missing protected references or unexpected v1 audit')
    stage = json.loads((staged / 'staging.json').read_text())
    source = stage['source']
    download = context / 'catmus-source/download.json'
    verify(download, stage['download_record_sha256'])
    if (source != json.loads(download.read_text()) or source['kind'] != 'catmus'
            or source['repository'] != 'CATMuS/medieval' or source['publisher_test_used'] is not False
            or source['revision'] != catmus_review.CARD.rsplit('/', 1)[1]
            or not source['files'] or any(not f['path'].startswith('train/') for f in source['files'])):
        raise ValueError('Unexpected CATMuS source or publisher split')
    manifest = staged / 'manifest-staged.csv'
    verify(manifest, stage['manifest_sha256'])
    rows = read_csv(manifest)
    groups = {}
    counts = Counter(r['partition'] for r in rows)
    if set(counts) != {'train', 'validation'} or counts != stage['counts']:
        raise ValueError('Unexpected v2 split')
    for r in rows:
        validate_catmus_development(r)
        if r['training_approved'] != 'false' or groups.setdefault(r['group'], r['partition']) != r['partition']:
            raise ValueError('Expected unapproved, manuscript-disjoint development rows')
    if Counter(groups.values()) != stage['groups']:
        raise ValueError('Unexpected v2 group counts')
    if not review.exists():
        args = SimpleNamespace(staged=staged, output=review, **specs)
        args.inventory = Path(args.inventory)
        catmus_review.audit(args)
    else:
        for path, digest in specs['protected'] + specs['protected_jsonl']:
            verify(path, digest)
        verify(specs['inventory'], specs['inventory_sha256'])
    audit = json.loads((review / 'audit.json').read_text())
    expected = dict(specs, staged=str(staged), manifest_sha256=stage['manifest_sha256'], groups=len(groups),
                    partitions=dict(counts), lines=len(rows), publisher_gen_split={'train': len(rows)},
                    pending_date_groups=sorted({r['group'] for r in rows if r.get('date_review') == 'CONFLICT_PENDING'}))
    if audit['reserved_test_evaluated'] is not False or any(audit[k] != v for k, v in expected.items()):
        raise ValueError('Existing v2 audit differs from the pinned inputs. Review files preserved.')
    decisions = read_csv(review / 'rights-review.csv')
    if len(decisions) != len(groups) or {r['group']: r['partition'] for r in decisions} != groups:
        raise ValueError('Review must cover every v2 manuscript once, in its original partition')
    path = review / 'cross-partition-candidates.csv'
    fields = ('rank', 'centered_ink_cosine', 'validation_id', 'train_id', 'validation_group', 'train_group')
    if path.exists():
        for r in rows:
            safe_image(staged, r)
    else:
        csv_write(path, _rank(staged, rows), fields)
    return dict(review=str(review), lines=len(rows), partitions=dict(counts), groups=stage['groups'],
                publisher_gen_split=audit['publisher_gen_split'], reserved_test_evaluated=False,
                exact_overlap_matches=len(audit['exact_overlaps']), pending_date_groups=audit['pending_date_groups'],
                rights_decisions=dict(Counter(r['rights_decision'] for r in decisions)),
                parent_and_near_overlap=dict(Counter(r['parent_and_near_overlap_review'] for r in decisions)),
                visual_candidates=str(path), scope=audit['scope'],
                note='Ranked v2 train/validation similarities only. No protected near-overlap clearance or training approval.')


def _evidence(row):
    fields = [('source_reference', 'Source'), ('publisher_licence', 'Dataset'), ('institution_policy', 'Policy'),
              ('item_rights_evidence', 'Item'), ('date_review_reference', 'Date')]
    return ' · '.join(f'<a href="{escape(row[k])}" target="_blank" rel="noopener noreferrer">{label}</a>'
                      for k, label in fields if re.fullmatch(r'https://[a-zA-Z0-9.-]+(?:/[^\s\\<>"]*)?', row[k])) or '—'


def _preview(staged, row):
    with safe_image(staged, row).open('rb') as f:
        data = f.read(256 * 1024 + 1)
    if len(data) > 256 * 1024:
        return 'Preview exceeds 256 KiB'
    with Image.open(BytesIO(data)) as image:
        if image.format not in ('PNG', 'JPEG', 'WEBP') or image.width * image.height > 4_000_000:
            return 'Preview unavailable'
        mime = Image.MIME[image.format]
    return f'<img width="340" alt="Staged line" src="data:{mime};base64,{b64encode(data).decode()}">'


def review_html(context: Path, result: dict) -> str:
    staged = context / 'catmus-staged-v2'
    review = context / 'catmus-review-v2'
    manifest = staged / 'manifest-staged.csv'
    verify(manifest, json.loads((review / 'audit.json').read_text())['manifest_sha256'])
    rows = {r['id']: r for r in read_csv(manifest)}
    names = {}
    html = ['<h2>CATMuS manuscript review</h2>',
            '<p>Local non-commercial research only. Keep this report private. Review each manuscript before approval.</p>',
            f'<p>{int(result["lines"])} staged lines · {int(result["exact_overlap_matches"])} exact overlap matches</p>',
            '<div class="scroll"><table><thead><tr><th>Manuscript</th><th>Split</th><th>Lines</th><th>Dates</th>'
            '<th>Rights</th><th>Parent and near overlap</th><th>Evidence</th></tr></thead><tbody>']
    for r in read_csv(review / 'rights-review.csv'):
        names[r['group']] = r['shelfmark'] or r['group']
        dates = 'Conflict pending' if r['group'] in result['pending_date_groups'] else '–'.join(filter(None, (r['date_min'], r['date_max'])))
        cells = (names[r['group']], r['partition'], r['lines'], dates or 'Unknown', r['rights_decision'], r['parent_and_near_overlap_review'])
        html.append('<tr>' + ''.join(f'<td>{escape(v)}</td>' for v in cells) + f'<td>{_evidence(r)}</td></tr>')
    html.append('</tbody></table></div><details><summary>Inspect the closest staged line pairs</summary>'
                '<p>Higher cosine scores mean more similar ink patterns. These comparisons cover the staged splits only. '
                'Check protected collections separately for near duplicates and shared parent images.</p>'
                '<div class="scroll"><table><thead><tr><th>Rank</th><th>Cosine</th><th>Validation</th><th>Train</th></tr></thead><tbody>')
    for pair in read_csv(review / 'cross-partition-candidates.csv')[:8]:
        html.append(f'<tr><td>{int(pair["rank"])}</td><td>{float(pair["centered_ink_cosine"]):.4f}</td>')
        for split in ('validation', 'train'):
            row = rows[pair[split + '_id']]
            if row['partition'] != split or row['group'] != pair[split + '_group']:
                raise ValueError('Candidate does not match the staged partition and manuscript')
            html.append(f'<td>{escape(names[row["group"]])}<div>{_preview(staged, row)}</div></td>')
        html.append('</tr>')
    return ''.join(html) + '</tbody></table></div></details>'
