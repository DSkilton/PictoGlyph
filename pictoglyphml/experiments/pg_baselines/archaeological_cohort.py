"""Prepare an evidence-linked, group-held-out archaeological cohort for issue 31."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from pictoglyphml.experiments.pg_extended_research import common
from .inputs import clean, context_coverage, development, encode_context, reviewed_context
from .symbol_associations import write_index, lookup

DECISIONS = ('occurrence_id', 'revision_sha256', 'label', 'label_reviewer', 'label_evidence', 'training_approved', 'near_duplicates_reviewed', 'duplicate_review_evidence', 'duplicate_cluster', 'sequence_id', 'context_reviewer', 'context_evidence')
HOLDOUT = ('observation_id', 'revision_sha256', 'duplicate_cluster', 'sequence_id', 'reviewer', 'evidence', 'near_duplicates_reviewed')
RELEASE = ('id', 'image_path', 'sha256', 'label', 'label_kind', 'group', 'partition', 'training_approved', 'duplicate_cluster', 'sequence_id', 'observation_id', 'revision_sha256', 'source_image_sha256', 'label_reviewer', 'label_evidence', 'rights_evidence')
CONTEXT = ('id', 'sha256', 'date_start', 'date_end', 'location', 'material', 'route', 'reviewer', 'evidence')
NUMBER = re.compile(r'-?\d+')
WITH_CROP_REVIEW = (*DECISIONS, 'crop_reviewed', 'crop_evidence')
BENCHMARK_READY = 'READY_FOR_LOCAL_DEVELOPMENT_BENCHMARK'
INTERPRETATION_READY = 'READY_FOR_INTERPRETATION_REVIEW'


def strict_csv(path, columns, alternative=None):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(columns) and (not alternative or reader.fieldnames != list(alternative)):
            raise ValueError(f'Expected exact CSV columns: {columns}')
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError('Malformed CSV row')
    return rows


def approved_observations(directory):
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    path = directory / 'observations.jsonl'
    if common.sha(path) != manifest.get('observations_sha256'):
        raise ValueError('Observation export checksum mismatch')
    records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not records or len({r['observation_id'] for r in records}) != len(records):
        raise ValueError('Empty or repeated observation IDs')
    for record in records:
        content = {k: v for k, v in record.items() if k != 'revision_sha256'}
        digest = hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        if record.get('schema_version') != 1 or record.get('revision_sha256') != digest:
            raise ValueError('Observation revision checksum mismatch')
    if manifest.get('review_gate_passed') is not True or not manifest.get('release_review_sha256'):
        raise ValueError('Expected an immutable export from the reviewed release gate')
    if any(r['grouping_status'] != 'REVIEWED' or not r['geometry_eligible'] or r['partition'] not in ('reference', 'validation', 'test') or r['review'].get('rights_reviewed') != 'YES' or r['review'].get('boxes_reviewed') != 'YES' or not str(r['review'].get('rights_evidence') or '').strip() for r in records):
        raise ValueError('Unreviewed grouping, rights, geometry or partition')
    return records, manifest


def template(directory, output, holdout_output):
    records, _ = approved_observations(directory)
    rows = []
    audit = []
    columns = DECISIONS
    for obs in records:
        audit.append({'observation_id': obs['observation_id'], 'revision_sha256': obs['revision_sha256']})
        if obs['partition'] == 'test':
            continue
        for occurrence in obs['occurrences']:
            if occurrence.get('bbox') and occurrence.get('review_status') in {'PENDING', 'BOX_REVIEW_AT_GROUP_LEVEL', 'REVIEWED'}:
                if occurrence['review_status'] == 'PENDING':
                    columns = WITH_CROP_REVIEW
                rows.append({'occurrence_id': occurrence['occurrence_id'], 'revision_sha256': obs['revision_sha256']})
    if not rows:
        raise ValueError('No reviewed development crops')
    common.csv_write(output, rows, columns)
    common.csv_write(holdout_output, audit, HOLDOUT)
    return len(rows)


def holdout_review(path, records):
    rows = strict_csv(path, HOLDOUT)
    by_id = {record['observation_id']: record for record in records}
    if len(rows) != len(by_id) or {row['observation_id'] for row in rows} != set(by_id):
        raise ValueError('Holdout audit must cover every reviewed observation exactly once')
    seen = set()
    owners = {'duplicate_cluster': {}, 'sequence_id': {}}
    result = {}
    for row in rows:
        oid = row['observation_id']
        if oid in seen or row['revision_sha256'] != by_id[oid]['revision_sha256'] or row['near_duplicates_reviewed'].strip() != 'YES' or not clean(row['reviewer']) or not clean(row['evidence']):
            raise ValueError('Missing or stale holdout duplicate review')
        seen.add(oid)
        partition = by_id[oid]['partition']
        for field in owners:
            value = row[field].strip()
            if value and value in owners[field] and owners[field][value] != partition:
                raise ValueError(f'Cross-partition {field} in holdout audit')
            if value:
                owners[field][value] = partition
        result[oid] = row
    return result


def assertion(meta, key):
    entry = meta.get(key, {})
    if entry.get('status') not in ('VERIFIED', 'SOURCE_RECORDED'):
        return None
    if not str(entry.get('source') or '').strip() or entry.get('value') in (None, ''):
        raise ValueError(f'Incomplete context source: {key}')
    return entry


def context_for(obs, decision):
    meta = obs['metadata']
    selected = {name: assertion(meta, source) for name, source in (('location', 'place'), ('material', 'material'), ('route', 'trade_routes'), ('start', 'date_from'), ('end', 'date_to'))}
    if bool(selected['start']) != bool(selected['end']):
        raise ValueError('Date requires independently recorded start and end')
    fields = {}
    if selected['start']:
        start, end = (selected[k]['value'] for k in ('start', 'end'))
        if type(start) not in (int, str) or type(end) not in (int, str) or not NUMBER.fullmatch(str(start)) or not NUMBER.fullmatch(str(end)) or not -100000 <= int(start) <= int(end) <= 100000:
            raise ValueError('Invalid signed date interval')
        fields.update(date_start=str(start), date_end=str(end))
    for name in ('location', 'material', 'route'):
        entry = selected[name]
        if entry:
            value = entry['value']
            if not isinstance(value, str) or not value.strip() or value.strip().casefold() in ('unknown', 'uncertain', 'none', 'null', 'n/a', 'not recorded'):
                raise ValueError(f'Expected a single reviewed category for {name}')
            fields[name] = value.strip()
    if fields and not all(decision[k].strip() for k in ('context_reviewer', 'context_evidence')):
        raise ValueError('Supplied context needs separate reviewer and evidence')
    return fields, {k: v for k, v in selected.items() if v}


def crop(source, sha, bbox):
    if common.sha(source) != sha:
        raise ValueError('Source image checksum mismatch')
    with Image.open(source) as image:
        if getattr(image, 'n_frames', 1) != 1 or image.getexif().get(274, 1) != 1:
            raise ValueError('Source raster/orientation needs review')
        if not isinstance(bbox, list) or len(bbox) != 4 or any(type(v) is not int for v in bbox) or not (0 <= bbox[0] < bbox[2] <= image.width and 0 <= bbox[1] < bbox[3] <= image.height):
            raise ValueError('Invalid reviewed crop geometry')
        image = ImageOps.exif_transpose(image).convert('RGB').crop(tuple(bbox))
        if image.width * image.height > 4_000_000:
            raise ValueError('Crop exceeds benchmark image limit')
        output = io.BytesIO()
        image.save(output, format='PNG')
    data = output.getvalue()
    if len(data) > 20_000_000:
        raise ValueError('Crop exceeds benchmark byte limit')
    return data


def reviewed_selection(directory, decisions_file, holdout_file):
    records, source_manifest = approved_observations(directory)
    holdouts = holdout_review(holdout_file, records)
    choices = strict_csv(decisions_file, DECISIONS, WITH_CROP_REVIEW)
    selected = {}
    for row in choices:
        oid = row['occurrence_id'].strip()
        if not oid or oid in selected:
            raise ValueError('Duplicate or empty occurrence decision')
        selected[oid] = row
    if not selected:
        raise ValueError('No selected approved crops')
    members = []
    owners = {key: {} for key in ('artefact', 'inscription', 'source_group', 'source_image')}
    known = set()
    for obs in records:
        partition = {'reference': 'train', 'validation': 'validation', 'test': 'test'}[obs['partition']]
        for key, value in (('artefact', obs['artefact_id']), ('inscription', obs['inscription_id']), ('source_group', obs['source_image']['split_group']), ('source_image', obs['source_image']['image_sha256'])):
            if not value or (value in owners[key] and owners[key][value] != partition):
                raise ValueError(f'Cross-partition or missing {key}: {value}')
            owners[key][value] = partition
        for occurrence in obs['occurrences']:
            oid = occurrence['occurrence_id']
            if oid in known:
                raise ValueError('Repeated occurrence in export')
            known.add(oid)
            if oid not in selected:
                continue
            if partition == 'test':
                raise ValueError('Reserved test occurrence selected')
            decision = selected[oid]
            if any(decision[key].strip() != holdouts[obs['observation_id']][key].strip() for key in ('duplicate_cluster', 'sequence_id')):
                raise ValueError('Crop duplicate review differs from observation holdout audit')
            required = ('label', 'label_reviewer', 'label_evidence', 'duplicate_review_evidence')
            if (decision['revision_sha256'] != obs['revision_sha256'] or decision['training_approved'].strip().lower() != 'true'
                    or decision['near_duplicates_reviewed'].strip() != 'YES' or not all(clean(decision[k]) for k in required)):
                raise ValueError(f'Missing explicit training, label or duplicate-review evidence: {oid}')
            status = occurrence.get('review_status')
            crop_review = decision.get('crop_reviewed', '').strip()
            if status not in {'PENDING', 'BOX_REVIEW_AT_GROUP_LEVEL', 'REVIEWED'} or not occurrence.get('bbox'):
                raise ValueError(f'Unreviewed crop: {oid}')
            if status == 'PENDING' or crop_review:
                if crop_review != 'YES' or not clean(decision.get('crop_evidence', '')):
                    raise ValueError(f'Explicit crop review and evidence required: {oid}')
            members.append((obs, occurrence, decision))
    if set(selected) - known:
        raise ValueError('Decision references unknown occurrence')
    return members, source_manifest, holdouts


def associations(directory, decisions_file, holdout_file, output):
    directory, decisions_file, holdout_file, output = (Path(p).resolve() for p in (directory, decisions_file, holdout_file, output))
    if output.exists() or output.is_relative_to(directory):
        raise ValueError('Use a fresh directory outside the observation release')
    pins = {path: common.sha(path) for path in (directory / 'manifest.json', decisions_file, holdout_file)}
    members, manifest, _ = reviewed_selection(directory, decisions_file, holdout_file)
    inputs = dict(observations_sha256=manifest['observations_sha256'], manifest_sha256=pins[directory / 'manifest.json'],
                  decisions_sha256=pins[decisions_file], holdout_sha256=pins[holdout_file], preparation_sha256=common.sha(__file__))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.associations-', dir=output.parent) as temp:
        stage = Path(temp)
        report = write_index(stage, members, inputs)
        for path, expected in pins.items():
            common.verify(path, expected)
        common.verify(directory / 'observations.jsonl', manifest['observations_sha256'])
        stage.rename(output)
    return report


def cohort_coverage(records, train_count, for_interpretation):
    if for_interpretation:
        return {'coverage': context_coverage(records, train_count, require_complete=False)}
    return encode_context(records, train_count)[1]


def prepare(directory, decisions_file, holdout_file, image_root, output, *, for_interpretation=False):
    directory, decisions_file, holdout_file, image_root, output = (Path(p).resolve() for p in (directory, decisions_file, holdout_file, image_root, output))
    if output.exists() or output in (decisions_file, holdout_file) or any(output.is_relative_to(p) for p in (directory, image_root)):
        raise ValueError('Use a fresh output outside the inputs and image root')
    members, source_manifest, holdouts = reviewed_selection(directory, decisions_file, holdout_file)
    crop_rows, context_rows, provenance, blobs = [], [], [], {}
    for obs, occurrence, decision in members:
        oid = occurrence['occurrence_id']
        partition = 'train' if obs['partition'] == 'reference' else 'validation'
        source = (image_root / obs['source_image']['image_path']).resolve(strict=True)
        if not source.is_relative_to(image_root) or not source.is_file():
            raise ValueError('Source image outside image root')
        raw = crop(source, obs['source_image']['image_sha256'], occurrence['bbox'])
        digest = hashlib.sha256(raw).hexdigest()
        image_path = f'images/{digest[:2]}/{digest}.png'
        if image_path in blobs:
            raise ValueError('Duplicate crop bytes in cohort')
        blobs[image_path] = raw
        row = dict(id=oid, image_path=image_path, sha256=digest, label=decision['label'].strip(), label_kind='reviewed symbol identity',
                   group=f'artefact:{obs["artefact_id"]}', partition=partition, training_approved='true',
                   duplicate_cluster=decision['duplicate_cluster'].strip(), sequence_id=decision['sequence_id'].strip(),
                   observation_id=obs['observation_id'], revision_sha256=obs['revision_sha256'], source_image_sha256=obs['source_image']['image_sha256'],
                   label_reviewer=decision['label_reviewer'].strip(), label_evidence=decision['label_evidence'].strip(), rights_evidence=obs['review']['rights_evidence'])
        crop_rows.append(row)
        fields, assertions = context_for(obs, decision)
        if fields:
            context_rows.append(dict(id=oid, sha256=digest, **fields, reviewer=decision['context_reviewer'].strip(), evidence=decision['context_evidence'].strip()))
        provenance.append(dict(id=oid, observation_id=obs['observation_id'], revision_sha256=obs['revision_sha256'], artefact_id=obs['artefact_id'],
                               inscription_id=obs['inscription_id'], source_image_sha256=obs['source_image']['image_sha256'], bbox=occurrence['bbox'],
                               review=obs['review'], source_assertion=occurrence.get('source_assertion'), label_review=decision,
                               occurrence_metadata=occurrence.get('metadata', {}), observation_metadata=obs['metadata'], context_assertions=assertions,
                               context_review={k: decision[k] for k in ('context_reviewer', 'context_evidence')},
                               duplicate_cluster=decision['duplicate_cluster'], sequence_id=decision['sequence_id']))
    crop_rows.sort(key=lambda r: (r['partition'] != 'train', r['id']))
    context_rows.sort(key=lambda r: r['id'])
    if not for_interpretation:
        if not context_rows:
            raise ValueError('No reviewed contextual evidence')
        train_labels = {r['label'] for r in crop_rows if r['partition'] == 'train'}
        if len(train_labels) < 2 or not train_labels.intersection(r['label'] for r in crop_rows if r['partition'] == 'validation'):
            raise ValueError('Need two train labels and a supported validation class')
    with tempfile.TemporaryDirectory(prefix='.cohort-', dir=output.parent) as temp:
        stage = Path(temp)
        manifest, context = stage / 'manifest.csv', stage / 'context.csv'
        common.csv_write(manifest, crop_rows, RELEASE)
        common.csv_write(context, context_rows, CONTEXT)
        train, validation = development(manifest, common.sha(manifest), symbol_task=not for_interpretation)
        values = reviewed_context(context, common.sha(context), train + validation)
        coverage = cohort_coverage(values, len(train), for_interpretation)
        for path, raw in blobs.items():
            dest = stage / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
        common.json_write(stage / 'provenance.json', {'observations_sha256': source_manifest['observations_sha256'], 'observation_manifest_sha256': common.sha(directory / 'manifest.json'), 'decisions_sha256': common.sha(decisions_file), 'holdout_review_sha256': common.sha(holdout_file), 'preparation_code_sha256': common.sha(__file__), 'holdout_reviews': list(holdouts.values()), 'records': provenance, 'reserved_test_evaluated': False, 'limits': 'Declared groups and exact bytes checked; undeclared aliases and near duplicates require independent review.'})
        status = INTERPRETATION_READY if for_interpretation else BENCHMARK_READY
        common.json_write(stage / 'validation.json', {'status': status, 'train': len(train), 'validation': len(validation), 'labels': dict(Counter(r['label'] for r in crop_rows)), 'context': coverage, 'manifest_sha256': common.sha(manifest), 'context_sha256': common.sha(context), 'provenance_sha256': common.sha(stage / 'provenance.json'), 'source_observations_sha256': source_manifest['observations_sha256'], 'decisions_sha256': common.sha(decisions_file), 'holdout_review_sha256': common.sha(holdout_file), 'reserved_test_evaluated': False})
        shutil.move(stage, output)
    return json.loads((output / 'validation.json').read_text())


def validate_cohort(directory):
    directory = Path(directory).resolve(strict=True)
    report = json.loads((directory / 'validation.json').read_text(encoding='utf-8'))
    if report.get('status') not in (BENCHMARK_READY, INTERPRETATION_READY) or report.get('reserved_test_evaluated') is not False:
        raise ValueError('Unexpected cohort validation status')
    for_interpretation = report['status'] == INTERPRETATION_READY
    common.verify(directory / 'provenance.json', report['provenance_sha256'])
    train, validation = development(directory / 'manifest.csv', report['manifest_sha256'], symbol_task=not for_interpretation)
    context = reviewed_context(directory / 'context.csv', report['context_sha256'], train + validation)
    coverage = cohort_coverage(context, len(train), for_interpretation)
    if (len(train), len(validation), coverage) != (report['train'], report['validation'], report['context']):
        raise ValueError('Validation counts or context coverage changed')
    for row in train + validation:
        common.safe_image(directory, row)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    draft = sub.add_parser('template', help='Generate an empty review worksheet; does not approve anything')
    draft.add_argument('--observations', type=Path, required=True)
    draft.add_argument('--output', type=Path, required=True)
    draft.add_argument('--holdout-output', type=Path, required=True)
    build = sub.add_parser('build', help='Require explicit crop approval and reviewed metadata')
    index = sub.add_parser('associations', help='Link reviewed reference symbols to recorded metadata without fitting a model')
    for command in (build, index):
        command.add_argument('--observations', type=Path, required=True)
        command.add_argument('--decisions', type=Path, required=True)
        command.add_argument('--holdout-audit', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
    build.add_argument('--image-root', type=Path, required=True)
    build.add_argument('--for-interpretation', action='store_true', help='Allow a single symbol and sparse context for separate interpretation targets')
    query = sub.add_parser('lookup', help='Show the recorded associations for one reviewed symbol ID')
    query.add_argument('--index', type=Path, required=True)
    query.add_argument('--symbol', required=True)
    query.add_argument('--evidence', action='store_true', help='Include each matching occurrence and the original assertions')
    check = sub.add_parser('validate', help='Recheck frozen release, context, provenance and all crop bytes')
    check.add_argument('--cohort', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == 'template':
        print(json.dumps({'unapproved_rows': template(args.observations, args.output, args.holdout_output)}))
    elif args.action == 'associations':
        print(json.dumps(associations(args.observations, args.decisions, args.holdout_audit, args.output), indent=2))
    elif args.action == 'lookup':
        print(json.dumps(lookup(args.index, args.symbol, args.evidence), indent=2, ensure_ascii=False))
    elif args.action == 'build':
        report = prepare(args.observations, args.decisions, args.holdout_audit, args.image_root, args.output, for_interpretation=args.for_interpretation)
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(validate_cohort(args.cohort), indent=2))


if __name__ == '__main__':
    main()
