"""Prepare reviewable Latin transcription candidates; never approve training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

FIELDS = ('LIST-ID', 'EDCS-ID', 'EDH-ID', 'trismegistos_uri', 'language', 'clean_text_conservative', 'province_label_clean', 'material_clean', 'not_before', 'not_after')
MISSING = {'', 'null', 'none', 'nan', 'n/a', 'unknown'}
SOURCE_MD5 = '7cf36f697754f374f6c93365c0c14a32'


def clean(value):
    value = '' if value is None else str(value).strip()
    return None if value.casefold() in MISSING else value


def normalise(value):
    value = clean(value)
    if value is None:
        return None
    value = unicodedata.normalize('NFC', value)
    if not re.fullmatch(r'[A-Za-z\s]+', value) or re.search(r'\b(?:lt|gt)\b', value, re.I):
        return None
    return ''.join(value.upper().split()) or None


def year(value):
    try:
        number = float(value)
        return int(number) if math.isfinite(number) and number.is_integer() and abs(number) <= 10000 else None
    except (TypeError, ValueError):
        return None


def digest(path, algorithm='sha256'):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


class Groups:
    def __init__(self):
        self.parent = {}

    def root(self, key):
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def prepare(rows, min_letters=10, max_letters=256):
    if not 3 <= min_letters <= max_letters:
        raise ValueError('Invalid length bounds')
    groups, seen, aliases, candidates, rejected = Groups(), set(), {}, [], Counter()
    for row in rows:
        identifier = clean(row['LIST-ID'])
        if identifier is None or identifier in seen:
            raise ValueError('Missing or repeated LIST-ID')
        seen.add(identifier)
        groups.root(identifier)
        text = normalise(row['clean_text_conservative'])
        keys = [(field, clean(row[field])) for field in ('EDCS-ID', 'EDH-ID', 'trismegistos_uri')]
        keys.append(('normalised_text', text))
        for field, value in keys:
            if value is not None:
                groups.join(identifier, aliases.setdefault((field, value), identifier))
        if clean(row['language']) != 'L':
            rejected['non_latin_or_missing_language'] += 1
            continue
        if text is None:
            rejected['missing_or_non_plain_text'] += 1
            continue
        if not min_letters <= len(text) <= max_letters:
            rejected['outside_length_bounds'] += 1
            continue
        start, end = year(row['not_before']), year(row['not_after'])
        if start is None or end is None or start > end:
            rejected['missing_or_invalid_interval'] += 1
            continue
        context = {'language': 'Latin', 'script': 'Latin alphabet (transcription)', 'date_start': start, 'date_end': end, 'region': clean(row['province_label_clean']), 'material': clean(row['material_clean'])}
        candidates.append({'id': 'lire:' + identifier, 'list_id': identifier, 'signs': list(text), 'source': 'https://doi.org/10.5281/zenodo.7577788', 'context': context, 'source_aliases': {k: clean(row[k]) for k in ('EDCS-ID', 'EDH-ID', 'trismegistos_uri')}, 'training_approved': False, 'reading_order_verified': False})
    sizes = Counter()
    for record in candidates:
        group = 'lire:component:' + groups.root(record['list_id'])
        record['provisional_group'] = group
        sizes[group] += 1
    report = {'source_rows': len(seen), 'candidate_rows': len(candidates), 'rejected_rows': sum(rejected.values()), 'reasons': dict(rejected), 'provisional_groups': len(sizes), 'largest_group': max(sizes.values(), default=0), 'candidate_letters': sum(len(r['signs']) for r in candidates), 'context_nonmissing': {k: sum(r['context'][k] is not None for r in candidates) for k in ('region', 'material')}, 'min_letters': min_letters, 'max_letters': max_letters, 'training_approved': False, 'test_evaluated': False, 'limitations': ['Editorial transcription, not visual signs. ASCII letters only; case and whitespace removed; possible editorial tokens remain.', 'Group components connect exact normalised text and source aliases, including excluded records. They are not verified artefacts.', 'No near-duplicate review, cross-corpus holdout reconciliation, partition assignment or approval.']}
    return candidates, report


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--min-letters', type=int, default=10)
    parser.add_argument('--max-letters', type=int, default=256)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    if digest(source, 'md5') != SOURCE_MD5:
        raise ValueError('Unexpected LIRE v2.1 source checksum')
    before = digest(source)
    pf = pq.ParquetFile(source)
    rows = (row for batch in pf.iter_batches(batch_size=2048, columns=list(FIELDS)) for row in batch.to_pylist())
    candidates, report = prepare(rows, args.min_letters, args.max_letters)
    if digest(source) != before:
        raise ValueError('Source changed during preparation')
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / 'candidates.jsonl'
    with path.open('x', encoding='utf-8') as stream:
        for record in candidates:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    report.update(source=str(source), source_sha256=before, candidates_sha256=digest(path), implementation_sha256=digest(Path(__file__)))
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
