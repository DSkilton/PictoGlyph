"""Join approved publisher variants to reviewed edition metadata without reading images."""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..pg_extended_research.common import load_release, verify

RELEASE_SHA = 'a74c9130ce7179cc1406bd6315d7d6cb148aa4914b560cd1e32529fd658907c7'
CONTEXT_SHA = '2d20f6bcb696747dc8fdcc1bae226d6afd509ca8d6bad1cb6b59af4524901e50'
SOURCE = 'https://doi.org/10.5281/zenodo.18765466'
FIELDS = ('material', 'representation', 'region', 'period', 'date_start', 'date_end', 'reviewer', 'evidence')
MISSING = {'', 'unknown', 'uncertain', 'none', 'null', 'n/a', 'not recorded'}


def _value(value):
    value = (value or '').strip()
    return '' if value.casefold() in MISSING else value


def _context(path, identities):
    verify(path, CONTEXT_SHA)
    evidence = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'id', 'sha256', *FIELDS}.issubset(reader.fieldnames or []):
            raise ValueError('Unexpected Hiragana context schema')
        for record in reader:
            identity = identities.pop(record['id'], None)
            if identity is None or record['sha256'] != identity[0]:
                raise ValueError('Unknown, duplicate, reserved or mismatched Hiragana context')
            group = identity[1]
            metadata = {field: _value(record[field]) for field in FIELDS}
            if not metadata['reviewer'] or not metadata['evidence']:
                raise ValueError('Missing manuscript review evidence')
            if evidence.setdefault(group, metadata) != metadata:
                raise ValueError(f'Conflicting manuscript context for {group}')
    verify(path, CONTEXT_SHA)
    if any(group in evidence for _, group in identities.values()):
        raise ValueError('Only part of a manuscript received reviewed metadata')
    return evidence


def _dates(metadata):
    a, b = (int(metadata[k]) if metadata.get(k) else None for k in ('date_start', 'date_end'))
    if any(value is not None and abs(value) > 100000 for value in (a, b)) or (a is not None and b is not None and a > b):
        raise ValueError('Invalid catalogue edition interval')
    return (a, b) if a is not None and b is not None else (None, None)


def load(manifest: Path, context: Path) -> list[dict]:
    """Use each manuscript once. The tokens are a bag of variant counts with no sequence evidence."""
    identities, splits, counts = {}, {}, defaultdict(Counter)
    for record in load_release(manifest, RELEASE_SHA):
        if record['partition'] == 'test':
            continue
        group = record['group']
        match = re.fullmatch(r'classical-hiragana:(U\+[0-9A-F]{4,6})', record['label'])
        if not match or record.get('variant_unicode') != match[1] or record.get('source_url') != SOURCE:
            raise ValueError('Invalid publisher variant or source')
        if not re.fullmatch(r'classical-hiragana:[0-9]+', group) or record['id'] != 'classical-hiragana:' + record['sha256']:
            raise ValueError('Invalid Hiragana manuscript or image identity')
        counts[group][chr(int(match[1][2:], 16))] += 1
        splits[group] = record['partition']
        identities[record['id']] = record['sha256'], group
    verify(manifest, RELEASE_SHA)
    context_by_group = _context(context, identities)
    rows = []
    for group in sorted(counts):
        metadata = context_by_group.get(group, {})
        start, end = _dates(metadata)
        rows.append({
            'group': group, 'source': SOURCE, 'split': splits[group], 'script': 'Hiragana',
            'tokens': list(counts[group].elements()), 'ordered': False,
            'date_min': start, 'date_max': end, 'date_basis': 'catalogue_edition_date' if start is not None else '',
            'region_basis': 'reviewed_catalogue_region' if metadata.get('region') else '',
            **{k: metadata.get(k, '') for k in ('material', 'representation', 'region', 'period', 'evidence')}
        })
    return rows
