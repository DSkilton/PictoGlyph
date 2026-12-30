"""Descriptive symbol associations from approved reference occurrences."""

from __future__ import annotations

import json
from collections import defaultdict

from ..pg_extended_research import common
from .inputs import clean

FIELDS = {
    'script', 'language', 'style', 'material', 'region', 'place', 'period', 'date_from', 'date_to',
    'latitude', 'longitude', 'culture', 'religion', 'trade_routes', 'description',
}
SUMMARY = ('symbol', 'scope', 'field', 'value', 'status', 'occurrences', 'artefacts')
EVIDENCE_FILE = 'symbol_evidence.jsonl'
METADATA_FILE = 'symbol_metadata.csv'


def evidence_record(obs, sign, decision):
    return {
        'symbol': decision['label'].strip(), 'occurrence_id': sign['occurrence_id'],
        'observation_id': obs['observation_id'], 'revision_sha256': obs['revision_sha256'],
        'inscription_id': obs['inscription_id'], 'artefact_id': obs['artefact_id'],
        'source_image_sha256': obs['source_image']['image_sha256'], 'bbox': sign['bbox'],
        'label_review': decision, 'observation_review': obs['review'], 'source_assertion': sign.get('source_assertion'),
        'source_identity_status': sign.get('identity_status'), 'source_catalogue_code': sign.get('catalogue_code'),
        'observation_metadata': obs['metadata'], 'occurrence_metadata': sign.get('metadata', {}),
    }


def associations_for(record):
    for scope in ('observation', 'occurrence'):
        metadata = record[f'{scope}_metadata']
        for field in FIELDS.intersection(metadata):
            entry = metadata[field]
            status = entry.get('status')
            if status not in {'VERIFIED', 'SOURCE_RECORDED'}:
                continue
            value, source = entry.get('value'), entry.get('source')
            if not isinstance(source, str) or not clean(source):
                raise ValueError(f'Missing source for {field} at {record["occurrence_id"]}')
            if isinstance(value, str):
                value = clean(value)
            if value is None or value == '' or isinstance(value, bool) or value in ([], {}):
                continue
            if not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
            yield record['symbol'], scope, field, value, status


def write_index(output, members, inputs):
    references = [member for member in members if member[0]['partition'] == 'reference']
    if not references:
        raise ValueError('No approved reference occurrences for symbol associations')
    references.sort(key=lambda member: (member[2]['label'].strip(), member[1]['occurrence_id']))
    counts = defaultdict(lambda: defaultdict(int))
    locations = set()
    with (output / EVIDENCE_FILE).open('x', encoding='utf-8') as stream:
        for obs, sign, decision in references:
            record = evidence_record(obs, sign, decision)
            location = (record['source_image_sha256'], tuple(record['bbox']))
            if location in locations:
                raise ValueError('Repeated source crop in reference observations')
            locations.add(location)
            for association in associations_for(record):
                counts[association][record['artefact_id']] += 1
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n')
    rows = (dict(zip(SUMMARY, (*key, sum(by_artefact.values()), len(by_artefact)), strict=True))
            for key, by_artefact in sorted(counts.items()))
    common.csv_write(output / METADATA_FILE, rows, SUMMARY)
    report = {
        'partition': 'reference', 'symbol_field': 'label', 'symbols': len({m[2]['label'].strip() for m in references}),
        'occurrences': len(references), 'artefacts': len({m[0]['artefact_id'] for m in references}),
        'association_rows': len(counts), 'inputs': inputs, 'implementation_sha256': common.sha(__file__),
        'metadata_sha256': common.sha(output / METADATA_FILE), 'evidence_sha256': common.sha(output / EVIDENCE_FILE),
    }
    common.json_write(output / 'index.json', report)
    return report


def lookup(directory, symbol, evidence=False):
    report = json.loads((directory / 'index.json').read_text(encoding='utf-8'))
    common.verify(directory / METADATA_FILE, report['metadata_sha256'])
    common.verify(directory / EVIDENCE_FILE, report['evidence_sha256'])
    rows = [row for row in common.read_csv(directory / METADATA_FILE) if row['symbol'] == symbol]
    with (directory / EVIDENCE_FILE).open(encoding='utf-8') as stream:
        matches = [record for record in map(json.loads, stream) if record['symbol'] == symbol]
    result = dict(symbol=symbol, occurrences=len(matches), artefacts=len({r['artefact_id'] for r in matches}), associations=rows)
    if evidence:
        result['evidence'] = matches
    return result
