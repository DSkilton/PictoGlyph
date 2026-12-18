"""Read-only source profiling and conservative MEH sequence candidate preparation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from .pilot import digest

MEH_FIELDS = {'dataset', 'annotation_file', 'annotation_sha256', 'record_index', 'line_index', 'sign_index', 'level', 'gardiner', 'direction', 'source_split', 'split_group', 'status', 'error', 'raw_annotation', 'image_sha256', 'source_label'}
SOURCE_STATUS = 'SOURCE_PROVIDED_UNVERIFIED'
LIRE_FIELDS = ('LIST-ID', 'EDCS-ID', 'EDH-ID', 'trismegistos_uri', 'language', 'clean_text_conservative', 'diplomatic_text', 'province_label_clean', 'material_clean', 'not_before', 'not_after')


def identity(*values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def csv_rows(path, required):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not required <= set(reader.fieldnames or ()) or len(reader.fieldnames or ()) != len(set(reader.fieldnames or ())):
            raise ValueError(f'Unexpected CSV schema: {path}')
        for number, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f'Malformed CSV row {number}')
            yield number, row


def profile_manifest(path):
    counts = {k: Counter() for k in ('dataset', 'level', 'status', 'source_split', 'direction')}
    examples = defaultdict(list)
    before = digest(path)
    for number, row in csv_rows(path, MEH_FIELDS):
        for k, counter in counts.items():
            counter[row[k] or '(missing)'] += 1
        if row['gardiner'] and len(examples[row['level']]) < 5:
            examples[row['level']].append({'row': number, 'gardiner': row['gardiner'][:200], 'source_split': row['source_split'], 'direction': row['direction'], 'status': row['status']})
    if digest(path) != before:
        raise ValueError('Manifest changed during profiling')
    return {'path': str(path), 'sha256': before, 'counts': {k: dict(v) for k, v in counts.items()}, 'examples': dict(examples), 'training_approved': False}


def profile_lire(path):
    import pyarrow.parquet as pq
    before = digest(path)
    pf = pq.ParquetFile(path)
    fields = [k for k in LIRE_FIELDS if k in pf.schema_arrow.names]
    if 'LIST-ID' not in fields or 'clean_text_conservative' not in fields:
        raise ValueError('Unexpected LIRE schema')
    nonempty = Counter()
    sample = []
    for batch in pf.iter_batches(batch_size=1024, columns=fields):
        for row in batch.to_pylist():
            for key, value in row.items():
                if value is not None and str(value).strip():
                    nonempty[key] += 1
            if len(sample) < 8 and row.get('clean_text_conservative'):
                sample.append({k: str(v)[:250] if v is not None else None for k, v in row.items()})
    if digest(path) != before:
        raise ValueError('Parquet changed during profiling')
    return {'path': str(path), 'sha256': before, 'rows': pf.metadata.num_rows, 'columns': pf.schema_arrow.names, 'nonempty': dict(nonempty), 'examples': sample, 'training_approved': False, 'limitations': ['Textual transcription is not a visual glyph sequence.', 'Editorial notation, language, aliases, rights and date semantics require review. No tokenisation or split assignment.']}


def index(value):
    if not value.isascii() or not value.isdecimal():
        raise ValueError('Invalid sequence index')
    return int(value)


def key(row):
    return (row['dataset'], row['annotation_file'], row['annotation_sha256'], index(row['record_index']))


def candidate_line(page, line, signs):
    if page is None or line is None:
        raise ValueError('Missing parent page or line')
    rows = [page, line, *signs]
    if any(r['status'] != SOURCE_STATUS or r['error'] for r in rows):
        raise ValueError('Parent or sign requires review')
    if not page['split_group'] or not page['image_sha256'] or any(r['split_group'] != page['split_group'] or r['image_sha256'] != page['image_sha256'] for r in rows):
        raise ValueError('Missing or inconsistent page evidence')
    if any(r['source_split'] != page['source_split'] for r in rows):
        raise ValueError('Mixed source splits')
    direction = line['direction'].strip()
    if not direction or any(r['direction'].strip() != direction for r in signs):
        raise ValueError('Missing or inconsistent declared direction')
    raw = json.loads(line['raw_annotation'])
    raw_signs = raw.get('hieroglyphs') if isinstance(raw, dict) else None
    if not isinstance(raw_signs, list) or len(raw_signs) != len(signs) or len(signs) < 3:
        raise ValueError('Incomplete or short sign array')
    ordered = sorted(signs, key=lambda r: index(r['sign_index']))
    if [index(r['sign_index']) for r in ordered] != list(range(len(raw_signs))):
        raise ValueError('Duplicate or missing sign index')
    tokens = []
    for row, original in zip(ordered, raw_signs):
        token = row['gardiner'].strip()
        if not token or row['source_label'] != 'Hieroglyph' or not isinstance(original, dict) or original.get('text') != row['gardiner'] or original.get('label') != row['source_label'] or json.loads(row['raw_annotation']) != original:
            raise ValueError('Sign does not match original annotation')
        tokens.append(token)
    k = (*key(line), index(line['line_index']))
    return {'id': 'meh:' + identity(*k), 'provisional_group': page['split_group'], 'source_split': page['source_split'] or None, 'signs': tokens, 'source': f"{line['annotation_file']}#{line['record_index']}/{line['line_index']}", 'annotation_sha256': line['annotation_sha256'], 'image_sha256': page['image_sha256'], 'declared_direction': direction, 'reading_order_verified': False, 'context': {'script': 'Egyptian hieroglyphs'}, 'training_approved': False}


def prepare_meh(path, output):
    path = path.resolve(strict=True)
    output = output.resolve()
    if output.exists() or output.is_relative_to(path.parent):
        raise ValueError('Use a fresh output outside the source manifest directory')
    before = digest(path)
    pages, lines, signs = {}, {}, defaultdict(list)
    for number, row in csv_rows(path, MEH_FIELDS):
        if row['dataset'] != 'MEH':
            raise ValueError(f'Expected MEH manifest at row {number}')
        k = key(row)
        level = row['level']
        if level == 'page':
            target = pages
        elif level in ('line', 'sign'):
            k = (*k, index(row['line_index']))
            if level == 'sign':
                signs[k].append(row)
                continue
            target = lines
        else:
            raise ValueError(f'Unexpected annotation level {level}')
        if k in target:
            raise ValueError(f'Duplicate parent annotation: {k}')
        target[k] = row
    candidates, rejected = [], []
    for k in sorted(set(lines) | set(signs)):
        try:
            candidates.append(candidate_line(pages.get(k[:-1]), lines.get(k), signs[k]))
        except (ValueError, TypeError, KeyError) as exc:
            rejected.append({'annotation': list(k), 'reason': str(exc)})
    if digest(path) != before:
        raise ValueError('Manifest changed during preparation')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.sequence-intake-', dir=output.parent) as temp:
        stage = Path(temp) / 'release'
        stage.mkdir()
        with (stage / 'candidates.jsonl').open('w', encoding='utf-8') as stream:
            for row in candidates:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        with (stage / 'rejected.jsonl').open('w', encoding='utf-8') as stream:
            for row in rejected:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        with (stage / 'groups.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['provisional_group', 'candidate_lines', 'signs', 'source_splits', 'reviewed_document_group', 'partition'])
            grouped = defaultdict(list)
            for row in candidates:
                grouped[row['provisional_group']].append(row)
            for group, rows in sorted(grouped.items()):
                writer.writerow([group, len(rows), sum(len(r['signs']) for r in rows), '|'.join(sorted({r['source_split'] or '(none)' for r in rows})), '', ''])
        report = {'source_manifest': str(path), 'source_sha256': before, 'candidates_sha256': digest(stage / 'candidates.jsonl'), 'rejected_sha256': digest(stage / 'rejected.jsonl'), 'implementation_sha256': digest(Path(__file__)), 'candidate_lines': len(candidates), 'provisional_page_groups': len({r['provisional_group'] for r in candidates}), 'signs': sum(len(r['signs']) for r in candidates), 'rejected_lines': len(rejected), 'reasons': dict(Counter(r['reason'] for r in rejected)), 'training_approved': False, 'limitations': ['Annotation array order is preserved, not verified reading order.', 'Page groups are not verified manuscripts.', 'Raw source labels are not independently canonicalised.', 'No split, licence, near-duplicate or reserved-holdout approval.']}
        write_json(stage / 'summary.json', report)
        if output.exists():
            raise FileExistsError(output)
        os.rename(stage, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('profile-manifest', 'profile-lire', 'prepare-meh'):
        command = commands.add_parser(name)
        command.add_argument('--source', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare-meh':
        result = prepare_meh(args.source, args.output)
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        result = (profile_manifest if args.command == 'profile-manifest' else profile_lire)(args.source)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k != 'examples'}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
