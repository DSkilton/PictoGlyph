"""Read the approved LiRE pilot for local, development-only transcription studies."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

RELEASE_SHA = 'd60ddb3d59c9312d4924930df7b0c16c266b0d0269dcddf71bba64ce35d7c46c'
APPROVAL_SHA = '2b5e286f4857953c81b56717adf945e646ade06c0bc848745e696a85fe0349ce'
SOURCE = 'https://doi.org/10.5281/zenodo.7577788'
CHECKS = ('rights', 'reading_order', 'canonical_signs', 'group_disjoint', 'near_duplicates', 'reserved_holdouts', 'context_leakage')


def _verified(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'LiRE checksum mismatch for {path.name}')
    return data


def _approved(path):
    approval = json.loads(_verified(path.with_name('approval.json'), APPROVAL_SHA))
    if approval.get('sha256') != RELEASE_SHA or approval.get('training_approved') is not True:
        raise ValueError('Missing approval for this LiRE release')
    review = json.loads(_verified(path.with_name('review.json'), approval['review_sha256']))
    if review.get('training_approved') is not True or review.get('approve_all_remaining_rows') is not True:
        raise ValueError('LiRE review has pending decisions')
    if not approval.get('reviewer') or review.get('reviewer') != approval['reviewer']:
        raise ValueError('Missing or mismatched LiRE reviewer')
    for key in CHECKS:
        if approval['checks'].get(key) is not True or review['checks'].get(key) is not True or not review['evidence'].get(key, '').strip():
            raise ValueError(f'Missing LiRE approval evidence for {key}')
    return _verified(path, RELEASE_SHA)


def _component(group, records):
    """Keep each transcription separate, and withhold conflicting component labels."""
    dates, regions, materials = set(), set(), set()
    for record in records:
        context = record['context']
        a, b = context['date_start'], context['date_end']
        if type(a) is not int or type(b) is not int or not -10000 <= a <= b <= 10000:
            raise ValueError('Invalid LiRE interval')
        dates.add((a, b))
        regions.add((context.get('region') or '').strip())
        materials.add((context.get('material') or '').strip())
    start, end = dates.pop() if len(dates) == 1 else (None, None)
    sequences = [record['signs'] for record in records]
    return {
        'group': group, 'split': records[0]['partition'], 'source': SOURCE, 'script': 'Latin', 'language': 'Latin',
        'date_min': start, 'date_max': end, 'date_basis': 'inscription_date' if start is not None else '',
        'region_basis': 'province_label_clean' if len(regions) == 1 and '' not in regions else '',
        'region': regions.pop() if len(regions) == 1 else '', 'material': materials.pop() if len(materials) == 1 else '',
        'ordered': True, 'tokens': [s for seq in sequences for s in seq],
        'sequences': sequences, 'sequence_ids': [r['id'] for r in records]
    }


def load(path: Path) -> list[dict]:
    """Group by the released alias/near-duplicate component, not by a guessed physical artefact."""
    records, ids, partitions, texts, aliases = defaultdict(list), set(), {}, {}, {}
    for line in _approved(path).splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        identifier, group, part = record['id'], record['group'], record['partition']
        if not identifier.startswith('lire:') or identifier in ids or not group.startswith('lire:component:'):
            raise ValueError('Invalid LiRE identity or component')
        ids.add(identifier)
        if part not in ('train', 'validation', 'test') or partitions.setdefault(group, part) != part:
            raise ValueError('LiRE component crosses partitions or has an invalid split')
        if part == 'test':
            continue
        if record['source'] != SOURCE or record['context']['language'] != 'Latin' or record.get('reading_order_verified') is not True:
            raise ValueError('Unverified LiRE source, language or order')
        signs = record['signs']
        if not isinstance(signs, list) or not 3 <= len(signs) <= 256 or not all(isinstance(s, str) and len(s) == 1 and 'A' <= s <= 'Z' for s in signs):
            raise ValueError('Invalid LiRE transcription')
        if texts.setdefault(tuple(signs), group) != group:
            raise ValueError('LiRE transcription leaks between components')
        for field, value in record['candidate_evidence']['source_aliases'].items():
            if value and aliases.setdefault((field, value), group) != group:
                raise ValueError('LiRE source alias leaks between components')
        records[group].append(record)
    if set(partitions.values()) != {'train', 'validation', 'test'}:
        raise ValueError('Missing LiRE partition')
    return [_component(group, records[group]) for group in sorted(records)]
