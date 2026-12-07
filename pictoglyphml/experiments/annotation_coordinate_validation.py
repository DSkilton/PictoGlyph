from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from PIL import Image

ROOT = Path('/mnt/i/PictoGlyph/data/research-datasets')
OUTPUT = Path('/mnt/e/ml/experiments/pictoglyph/annotation_review.html')
VERSION = '1.1.0'
CONVENTION = 'raw-raster-top-left-xyxy-half-open-assumed'
MAX_BYTES = 128 * 1024**2
MAX_PIXELS = 60_000_000
DECISIONS = {'ACCEPT', 'REJECT', 'UNCERTAIN'}
FIELDS = {'dataset', 'level', 'annotation_file', 'annotation_sha256', 'record_index', 'line_index', 'sign_index', 'image_path', 'image_sha256', 'width', 'height', 'orientation', 'declared_width', 'declared_height', 'x1', 'y1', 'x2', 'y2', 'source_label', 'gardiner', 'direction', 'split_group', 'status', 'error', 'raw_annotation'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def bounded_read(path):
    with path.open('rb') as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f'File exceeds byte limit: {path}')
    return data


def contained(path, root):
    result = Path(path).resolve(strict=True)
    if not result.is_relative_to(root.resolve()) or not result.is_file():
        raise ValueError(f'Outside dataset root or not a file: {path}')
    return result


def integer(value):
    if isinstance(value, bool) or not re.fullmatch(r'-?\d+', str(value)):
        raise ValueError(f'Expected integer: {value!r}')
    return int(value)


def index(value):
    result = integer(value)
    if result < 0:
        raise ValueError('Negative source index')
    return result


def geometry(box, width, height):
    x1, y1, x2, y2 = map(integer, box)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError('INVALID_GEOMETRY')
    return [x1, y1, x2, y2]


def verify_image(path, expected_sha, width, height):
    data = bounded_read(path)
    if digest(data) != expected_sha:
        raise ValueError('IMAGE_SHA_MISMATCH')
    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError('IMAGE_PIXEL_LIMIT')
        if image.size != (width, height) or image.getexif().get(274, 1) != 1 or getattr(image, 'n_frames', 1) != 1:
            raise ValueError('IMAGE_DIMENSION_OR_ORIENTATION_MISMATCH')
        image.load()
        # The browser uses the original file; restrict to common browser formats.
        if image.format not in {'JPEG', 'PNG', 'WEBP', 'GIF', 'BMP'}:
            raise ValueError('BROWSER_FORMAT_REVIEW')
    return data


def browser_uri(path):
    match = re.fullmatch(r'/mnt/([a-zA-Z])/(.+)', str(path))
    if match:
        return f'file:///{match[1].upper()}:/{quote(match[2], safe="/")}'
    return Path(path).as_uri()


def load_manifest(path):
    data = bounded_read(path)
    csv.field_size_limit(32 * 1024**2)
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''))
    if not FIELDS.issubset(reader.fieldnames or []):
        raise ValueError('Unexpected MEH manifest schema')
    rows = list(reader)
    if any(None in row or any(row[k] is None for k in FIELDS) for row in rows):
        raise ValueError('Malformed CSV row')
    if any(row['dataset'] != 'MEH' or row['level'] not in {'page', 'line', 'sign'} for row in rows):
        raise ValueError('Expected MEH page/line/sign rows only')
    return digest(data), rows


def row_key(row):
    return (row['annotation_file'], row['record_index'], row['line_index'], row['sign_index'], row['level'])


def stage(manifest, root):
    manifest_sha, rows = load_manifest(manifest)
    lookup = defaultdict(list)
    for row in rows:
        lookup[row_key(row)].append(row)
    source_cache, image_cache, path_cache, checked_parents, page_counts = {}, {}, {}, set(), {}

    def resolve_once(path):
        key = str(path)
        if key not in path_cache:
            path_cache[key] = contained(path, root / 'scripts/egyptian-meh/extracted')
        return path_cache[key]
    records, issues = [], [{'level': row['level'], 'source_key': list(row_key(row)), 'image_path': row['image_path'], 'reason': 'SOURCE_PARENT_REVIEW_REQUIRED', 'original_status': row['status'], 'original_error': row['error']} for row in rows if row['level'] != 'sign' and (row['status'] != 'SOURCE_PROVIDED_UNVERIFIED' or row['error'])]
    for row in rows:
        if row['level'] != 'sign':
            continue
        key = row_key(row)
        try:
            if row['status'] != 'SOURCE_PROVIDED_UNVERIFIED' or row['error']:
                raise ValueError('SOURCE_REVIEW_REQUIRED:' + row['error'])
            if len(lookup[key]) != 1:
                raise ValueError('DUPLICATE_SIGN_KEY')
            af, ri, li, si, _ = key
            r, l, s = map(index, (ri, li, si))
            parents = [lookup[(af, ri, '', '', 'page')], lookup[(af, ri, li, '', 'line')]]
            if any(len(p) != 1 or p[0]['status'] != 'SOURCE_PROVIDED_UNVERIFIED' or p[0]['error'] for p in parents):
                raise ValueError('PARENT_MISSING_DUPLICATE_OR_REVIEW')
            source = resolve_once(af)
            source_key = (source, row['annotation_sha256'])
            if source_key not in source_cache:
                data = bounded_read(source)
                if digest(data) != row['annotation_sha256']:
                    raise ValueError('ANNOTATION_SHA_MISMATCH')
                source_cache[source_key] = json.loads(data.decode('utf-8-sig'))
                if not isinstance(source_cache[source_key], list):
                    raise ValueError('INVALID_SOURCE_ANNOTATION_ARRAY')
                page_counts[source_key] = Counter(p.get('image_name') for p in source_cache[source_key] if isinstance(p, dict) and isinstance(p.get('image_name'), str))
            page = source_cache[source_key][r]
            line = page['lines'][l]
            sign = line['hieroglyphs'][s]
            for parent, original in zip(parents, (page, line)):
                parent_id = (id(parent[0]), source_key)
                if parent_id not in checked_parents:
                    if json.loads(parent[0]['raw_annotation']) != original:
                        raise ValueError('PARENT_RAW_ANNOTATION_MISMATCH')
                    checked_parents.add(parent_id)
                for field in ('annotation_sha256', 'image_path', 'image_sha256', 'width', 'height', 'orientation', 'declared_width', 'declared_height', 'split_group'):
                    if parent[0][field] != row[field]:
                        raise ValueError('PARENT_IMAGE_REFERENCE_MISMATCH:' + field)
            if json.loads(row['raw_annotation']) != sign:
                raise ValueError('RAW_ANNOTATION_MISMATCH')
            name = page['image_name']
            if not isinstance(name, str) or Path(name).name != name or '\\' in name:
                raise ValueError('INVALID_SOURCE_IMAGE_NAME')
            if page_counts[source_key][name] != 1:
                raise ValueError('DUPLICATE_SOURCE_PAGE_NAME')
            path = resolve_once(row['image_path'])
            if path != resolve_once(source.parent / 'images' / name):
                raise ValueError('SOURCE_IMAGE_PATH_MISMATCH')
            width, height = map(integer, (row['width'], row['height']))
            if width <= 0 or height <= 0 or width * height > MAX_PIXELS or integer(row['orientation']) != 1:
                raise ValueError('UNSUPPORTED_IMAGE_GEOMETRY')
            if (integer(row['declared_width']), integer(row['declared_height'])) != (width, height) or (page['original_width'], page['original_height']) != (width, height):
                raise ValueError('DECLARED_DIMENSIONS_MISMATCH')
            box = geometry([row[k] for k in ('x1', 'y1', 'x2', 'y2')], width, height)
            if any(type(sign.get(k)) is not int for k in ('x1', 'y1', 'x2', 'y2')) or box != [sign[k] for k in ('x1', 'y1', 'x2', 'y2')]:
                raise ValueError('SOURCE_BOX_MISMATCH')
            line_box = geometry([line['bbox'][k] for k in ('x1', 'y1', 'x2', 'y2')], width, height)
            if line_box != [integer(parents[1][0][k]) for k in ('x1', 'y1', 'x2', 'y2')]:
                raise ValueError('LINE_BOX_MISMATCH')
            if sign.get('label') != 'Hieroglyph' or row['source_label'] != 'Hieroglyph' or not row['gardiner'].strip() or row['gardiner'] != sign.get('text') or row['direction'] != str(line.get('direction', '')):
                raise ValueError('SOURCE_LABEL_OR_DIRECTION_MISMATCH')
            image_key = (path, row['image_sha256'], width, height)
            if image_key not in image_cache:
                try:
                    verify_image(*image_key)
                    image_cache[image_key] = None
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    image_cache[image_key] = str(exc)
            if image_cache[image_key] is not None:
                raise ValueError(image_cache[image_key])
            identifier = digest(encode([row['annotation_sha256'], r, l, s, row['image_sha256']]))
            records.append({'annotation_id': identifier, 'dataset': 'MEH', 'script_source_assertion': 'Egyptian hieroglyphic', 'image': {'path': str(path), 'sha256': row['image_sha256'], 'width': width, 'height': height, 'orientation': 1}, 'box': box, 'line_box': line_box, 'coordinate_convention': CONVENTION, 'source': {'annotation_file': str(source), 'sha256': row['annotation_sha256'], 'record_index': r, 'line_index': l, 'sign_index': s, 'raw_annotation': sign, 'manifest_sha256': manifest_sha, 'source_label': row['source_label'], 'gardiner': row['gardiner'], 'direction': row['direction'], 'split_group': row['split_group']}, 'geometry_status': 'AWAITING_HUMAN_REVIEW', 'source_label_status': 'SOURCE_PROVIDED_UNVERIFIED', 'databaseImportApproved': False, 'trainingDataApproved': False})
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, Image.DecompressionBombError) as exc:
            issues.append({'level': 'sign', 'source_key': list(key), 'image_path': row['image_path'], 'reason': str(exc), 'original_status': row['status'], 'original_error': row['error']})
    counts = Counter(r['annotation_id'] for r in records)
    duplicates = {k for k, v in counts.items() if v > 1}
    if duplicates:
        issues.extend({'annotation_id': r['annotation_id'], 'reason': 'DUPLICATE_CONTENT_ANNOTATION_ID'} for r in records if r['annotation_id'] in duplicates)
        records = [r for r in records if r['annotation_id'] not in duplicates]
    return manifest_sha, records, issues, Counter(r['level'] for r in rows)


def sample(records, count, seed):
    groups = defaultdict(list)
    for record in records:
        groups[record['image']['sha256']].append(record)
    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    for key in keys:
        groups[key].sort(key=lambda r: r['annotation_id'])
        rng.shuffle(groups[key])
    selected = []
    while keys and len(selected) < count:
        remaining = []
        for key in keys:
            if len(selected) == count:
                break
            selected.append(groups[key].pop())
            if groups[key]:
                remaining.append(key)
        keys = remaining
    return selected


def write_new(path, data):
    with path.open('xb') as stream:
        stream.write(data)


def jsonl(records):
    return ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in records).encode('utf-8')


def prepare(manifest, root, output, count, seed):
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError('Output must be outside dataset root')
    if output.exists():
        raise FileExistsError('Choose a new --output directory; existing evidence preserved')
    manifest = contained(manifest, root)
    manifest_sha, records, issues, levels = stage(manifest, root)
    if not records:
        raise ValueError(f'No eligible signs; first issues: {issues[:3]}')
    staged = jsonl(records)
    selected = sample(records, count, seed)
    packet = {'version': VERSION, 'manifest_sha256': manifest_sha, 'stage_sha256': digest(staged), 'seed': seed, 'items': [{'annotation_id': r['annotation_id'], 'image_uri': browser_uri(r['image']['path']), 'width': r['image']['width'], 'height': r['image']['height'], 'box': r['box'], 'line_box': r['line_box']} for r in selected]}
    raw = encode(packet)
    template = Path(__file__).with_name('annotation_review.html').read_text(encoding='utf-8')
    browser_packet = json.dumps({**packet, 'packet_sha256': digest(raw)}, ensure_ascii=True).replace('<', '\\u003c')
    html = template.replace('__PACKET__', browser_packet).encode('utf-8')
    summary = {'version': VERSION, 'created_utc': datetime.now(timezone.utc).isoformat(), 'manifest_path': str(manifest), 'manifest_sha256': manifest_sha, 'code_sha256': digest(Path(__file__).read_bytes()), 'template_sha256': digest(template.encode()), 'stage_sha256': digest(staged), 'packet_sha256': digest(raw), 'source_level_counts': dict(levels), 'eligible_signs': len(records), 'sign_issues': sum(i.get('level', 'sign') == 'sign' for i in issues), 'issue_levels': dict(Counter(i.get('level', 'sign') for i in issues)), 'unique_image_hashes': len({r['image']['sha256'] for r in records}), 'sampled_signs': len(selected), 'sampled_image_hashes': len({r['image']['sha256'] for r in selected}), 'coordinate_convention': CONVENTION, 'databaseImportApproved': False, 'trainingDataApproved': False, 'note': 'Source label unverified; review is geometry only. No crops, database writes or inference. Sample balances pages, not population prevalence.'}
    output.mkdir(parents=True, exist_ok=False)
    for name, data in [('staged_annotations.jsonl', staged), ('issues.jsonl', jsonl(issues)), ('review_packet.json', raw), ('review.html', html), ('summary.json', encode(summary))]:
        write_new(output / name, data)
    return summary


def evaluate(output, labels_path, root):
    summary = json.loads(bounded_read(output / 'summary.json'))
    if summary.get('version') != VERSION or summary.get('code_sha256') != digest(Path(__file__).read_bytes()):
        raise ValueError('IMPLEMENTATION_CHANGED_OR_WRONG_VERSION')
    packet_raw = bounded_read(output / 'review_packet.json')
    stage_raw = bounded_read(output / 'staged_annotations.jsonl')
    if digest(packet_raw) != summary['packet_sha256'] or digest(stage_raw) != summary['stage_sha256']:
        raise ValueError('STAGING_OR_PACKET_HASH_MISMATCH')
    packet = json.loads(packet_raw)
    if packet['stage_sha256'] != digest(stage_raw) or packet['manifest_sha256'] != summary['manifest_sha256']:
        raise ValueError('PACKET_IDENTITY_MISMATCH')
    if digest(bounded_read(contained(summary['manifest_path'], root))) != packet['manifest_sha256']:
        raise ValueError('MANIFEST_CHANGED')
    labels_raw = bounded_read(labels_path)
    labels = json.loads(labels_raw)
    if labels.get('version') != VERSION or labels.get('packet_sha256') != digest(packet_raw) or not isinstance(labels.get('decisions'), dict):
        raise ValueError('REVIEW_EXPORT_IDENTITY_MISMATCH')
    records = {r['annotation_id']: r for r in map(json.loads, stage_raw.splitlines())}
    allowed = {r['annotation_id'] for r in packet['items']}
    decisions = labels['decisions']
    if not decisions or not set(decisions).issubset(allowed):
        raise ValueError('INVALID_REVIEW_DECISIONS')
    for value in decisions.values():
        if not isinstance(value, dict) or set(value) != {'decision', 'note', 'reviewed_at'} or not isinstance(value['decision'], str) or value['decision'] not in DECISIONS or not isinstance(value['note'], str) or len(value['note']) > 2000 or not isinstance(value['reviewed_at'], str):
            raise ValueError('INVALID_REVIEW_RECORD')
        stamp = datetime.fromisoformat(value['reviewed_at'].replace('Z', '+00:00'))
        if stamp.tzinfo is None:
            raise ValueError('REVIEW_TIMESTAMP_REQUIRES_TIMEZONE')
    reviewer = labels.get('reviewer', '')
    if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 100:
        raise ValueError('REVIEWER_REQUIRED')
    checked_images, checked_sources = {}, {}
    results, blocked, accepted = [], [], []
    for identifier, entry in sorted(decisions.items()):
        r = records[identifier]
        image = r['image']
        source = r['source']
        decision = entry['decision']
        reason = None
        try:
            sk = (contained(source['annotation_file'], root / 'scripts/egyptian-meh/extracted'), source['sha256'])
            if sk not in checked_sources:
                try:
                    if digest(bounded_read(sk[0])) != sk[1]:
                        raise ValueError('ANNOTATION_CHANGED')
                    checked_sources[sk] = None
                except (OSError, ValueError) as exc:
                    checked_sources[sk] = str(exc)
            if checked_sources[sk] is not None:
                raise ValueError(checked_sources[sk])
            ik = (contained(image['path'], root / 'scripts/egyptian-meh/extracted'), image['sha256'], image['width'], image['height'])
            if ik not in checked_images:
                try:
                    verify_image(*ik)
                    checked_images[ik] = None
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    checked_images[ik] = str(exc)
            if checked_images[ik] is not None:
                raise ValueError(checked_images[ik])
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            reason = str(exc)
        record = {**r, 'geometry_status': {'ACCEPT': 'REVIEWER_ACCEPTED', 'REJECT': 'REVIEWER_REJECTED', 'UNCERTAIN': 'REVIEWER_UNCERTAIN'}[decision], 'review': {**entry, 'reviewer': reviewer.strip(), 'labels_sha256': digest(labels_raw), 'packet_sha256': digest(packet_raw), 'scope': 'bounding_box_geometry_only'}, 'reverification_status': 'BLOCKED' if reason else 'VERIFIED_BYTES', 'reverification_error': reason, 'rights_status': 'NOT_ASSESSED', 'coordinate_convention_status': 'ASSUMED_NOT_VERIFIED', 'databaseImportApproved': False, 'trainingDataApproved': False}
        results.append(record)
        if reason:
            blocked.append({'annotation_id': identifier, 'decision': decision, 'reason': reason})
        elif decision == 'ACCEPT':
            accepted.append(record)
    counts = Counter(v['decision'] for v in decisions.values())
    name = 'evaluation-' + digest(labels_raw)[:16]
    dest = output / name
    if dest.exists():
        raise FileExistsError(f'Existing evaluation retained: {dest}')
    dest.mkdir()
    report = {'version': VERSION, 'labels_sha256': digest(labels_raw), 'packet_sha256': digest(packet_raw), 'reviewed': len(results), 'unreviewed_sample': len(allowed)-len(results), 'decisions': dict(counts), 'accepted_fraction_definite': counts['ACCEPT'] / (counts['ACCEPT']+counts['REJECT']) if counts['ACCEPT']+counts['REJECT'] else None, 'verified_reviewed_image_paths': sum(v is None for v in checked_images.values()), 'accepted_staging_records': len(accepted), 'blocked_review_records': len(blocked), 'blocked_accepted_records': sum(r['decision'] == 'ACCEPT' for r in blocked), 'databaseImportApproved': False, 'trainingDataApproved': False, 'note': 'Descriptive sample geometry review, not detector accuracy or verified sign identity. Accepted records are staging proposals only.'}
    write_new(dest / 'reviewed_annotations.jsonl', jsonl(results))
    write_new(dest / 'accepted_geometry.jsonl', jsonl(accepted))
    write_new(dest / 'blocked.jsonl', jsonl(blocked))
    write_new(dest / 'summary.json', encode(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'evaluate'])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--count', type=int, default=120)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--labels', type=Path)
    args = parser.parse_args()
    if not 1 <= args.count <= 2000:
        parser.error('--count must be 1–2000')
    if args.command == 'evaluate' and not args.labels:
        parser.error('evaluate requires --labels')
    if args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('output must be outside dataset root')
    manifest = args.manifest or args.root / 'manifests/egyptian-annotations-v2/meh_manifest.csv'
    result = prepare(manifest, args.root, args.output, args.count, args.seed) if args.command == 'prepare' else evaluate(args.output, args.labels, args.root)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print('Output:', args.output, flush=True)


if __name__ == '__main__':
    main()
