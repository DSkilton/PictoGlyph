"""Keep reviewed occurrence interpretations separate from model inputs."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from ..pg_extended_research import common
from .inputs import clean

TARGETS = ('sense_id', 'semantic_category', 'sign_function', 'reading', 'script', 'language', 'period')
COLUMNS = ('id', 'sha256', 'revision_sha256', 'target', 'value', 'status', 'reviewer', 'evidence')
UNSCORED = {'UNCERTAIN', 'AMBIGUOUS', 'MODEL_SUGGESTED', 'SOURCE_RECORDED', 'NOT_RECORDED', 'NOT_APPLICABLE'}
ALTERNATIVES = re.compile(r'[,;|\r\n\[\]{}]|\S\s*/\s*\S|\s+or\s+', re.IGNORECASE)


def _sources(rows):
    sources = {}
    for row in rows:
        key = row.get('id')
        if row.get('partition') not in common.DEVELOPMENT or not key or key in sources or not row.get('group', '').strip():
            raise ValueError('Expected unique, grouped development occurrences')
        if not all(common.HEX.fullmatch((row.get(field) or '').lower()) for field in ('sha256', 'revision_sha256')):
            raise ValueError(f'Invalid image or revision checksum for {key}')
        sources[key] = row
    if not sources:
        raise ValueError('No development occurrences')
    return sources


def template(path, rows):
    sources = _sources(rows)
    entries = (dict(id=key, sha256=source['sha256'], revision_sha256=source['revision_sha256'], target=target)
               for key, source in sources.items() for target in TARGETS)
    common.csv_write(path, entries, COLUMNS)
    return len(sources) * len(TARGETS)


def load(path, expected_sha256, rows):
    common.verify(path, expected_sha256)
    sources = _sources(rows)
    answers = {target: {} for target in TARGETS}
    seen, periods = set(), {}
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError(f'Expected interpretation columns {COLUMNS}')
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f'Malformed interpretation row {reader.line_num}')
            key, target = row['id'], row['target']
            source = sources.get(key)
            if not source or target not in answers or (key, target) in seen:
                raise ValueError(f'Unknown or repeated interpretation {key}, {target}')
            seen.add((key, target))
            if any(row[field].lower() != source[field].lower() for field in ('sha256', 'revision_sha256')):
                raise ValueError(f'Stale image or revision for {key}')
            status = row['status'].strip()
            if status in UNSCORED or not any(row[field].strip() for field in COLUMNS[4:]):
                continue
            if status != 'VERIFIED' or not clean(row['reviewer']) or not clean(row['evidence']):
                raise ValueError(f'Expected VERIFIED with reviewer and evidence for {key}, {target}')
            value = clean(row['value'])
            if not value or value.upper() in UNSCORED or value == '?' or ALTERNATIVES.search(value):
                raise ValueError(f'Expected a single verified value for {key}, {target}')
            if target == 'period' and periods.setdefault(source['group'], value) != value:
                raise ValueError(f'Conflicting periods for group {source["group"]}')
            answers[target][key] = dict(row, value=value, status=status)
    common.verify(path, expected_sha256)
    return answers
