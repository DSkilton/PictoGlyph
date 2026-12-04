from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    from .contact_sheet import box_coordinates, comparison_panel, save_sheets
except ImportError:
    from contact_sheet import box_coordinates, comparison_panel, save_sheets

DEFAULT_MANIFEST = Path('/mnt/i/PictoGlyph/data/research-datasets/crops/multiscript-full-v1/crop_manifest.csv')
SUCCESS = {'CREATED', 'EXISTS'}
REQUIRED = {'crop_id', 'source_id', 'script', 'inscription_id', 'source_image_path', 'source_region_index', 'x', 'y', 'width', 'height', 'original_width', 'original_height', 'image_modality', 'status', 'error'}


def error_category(row):
    error = row['error']
    for pattern, category in [('Box extends outside', 'OUT_OF_BOUNDS'), ('Invalid coordinates', 'INVALID_COORDINATES'), ('invalid literal for int', 'INVALID_COORDINATES'), ('FileNotFoundError', 'MISSING_FILE'), ('PermissionError', 'PERMISSION'), ('UnidentifiedImageError', 'UNREADABLE_IMAGE')]:
        if pattern in error:
            return category
    return error.split(':', 1)[0] or 'UNSPECIFIED'


def dimension(row):
    try:
        w, h = int(row['original_width']), int(row['original_height'])
        return f'{w}x{h}' if w > 0 and h > 0 else 'UNKNOWN'
    except (ValueError, TypeError):
        return 'UNKNOWN'


def geometry(row):
    coords = box_coordinates(row)
    if coords is None:
        return 'UNKNOWN'
    x, y, w, h = coords
    if min(x, y) < 0 or min(w, h) <= 0:
        return 'INVALID'
    if max(w, h) / min(w, h) >= 3:
        return 'ELONGATED'
    return 'OTHER_VALID_SHAPE'


def grouped_rates(rows):
    groups = defaultdict(Counter)
    for row in rows:
        dimensions = {'source': row['source_id'], 'script': row['script'], 'inscription': f"{row['source_id']}:{row['inscription_id']}", 'source_image': row['source_image_path'], 'modality': row['image_modality'], 'image_dimensions': dimension(row), 'crop_geometry': geometry(row)}
        for field, value in dimensions.items():
            groups[field, value or 'UNKNOWN'][row['status']] += 1
    output = []
    for (field, value), counts in sorted(groups.items()):
        success = sum(counts[s] for s in SUCCESS)
        failed = counts['ERROR']
        evaluated = success + failed
        output.append({'field': field, 'value': value, 'successes': success, 'failures': failed, 'other': sum(counts.values()) - evaluated, 'evaluated': evaluated, 'failure_rate': failed / evaluated if evaluated else None})
    return output


def select_comparison(failure, successes):
    for basis, keys in [('same image', ('source_image_path',)), ('same inscription', ('source_id', 'inscription_id')), ('same source and modality', ('source_id', 'image_modality')), ('same source', ('source_id',))]:
        candidates = [row for row in successes if all(failure[key] and failure[key] == row[key] for key in keys)]
        if candidates:
            return min(candidates, key=lambda row: (row['crop_id'], row['source_region_index'])), basis
    return None, 'none'


def write_csv(path, rows, fields):
    with path.open('x', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyse(manifest, output=None):
    manifest = Path(manifest).resolve(strict=True)
    with manifest.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        if missing := REQUIRED - set(fields):
            raise ValueError(f'Missing manifest columns: {sorted(missing)}')
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError('Malformed manifest row')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = Path(output) if output else manifest.parent / 'failure-analysis' / stamp
    output.mkdir(parents=True, exist_ok=False)
    (output / 'annotated').mkdir()
    failures = [row for row in rows if row['status'] == 'ERROR']
    successes = [row for row in rows if row['status'] in SUCCESS]
    evidence = []
    pairs = []
    for index, row in enumerate(failures, 1):
        success, basis = select_comparison(row, successes)
        path = output / 'annotated' / f'failure_{index:04d}.png'
        comparison_panel(row, success, basis).save(path)
        pairs.append(path)
        evidence.append({**row, 'error_category': error_category(row), 'comparison_basis': basis, 'comparison_crop_id': success['crop_id'] if success else '', 'comparison_source_image': success['source_image_path'] if success else '', 'annotated_image': str(path.relative_to(output))})
    write_csv(output / 'crop_errors.csv', evidence, fields + ['error_category', 'comparison_basis', 'comparison_crop_id', 'comparison_source_image', 'annotated_image'])
    rates = grouped_rates(rows)
    write_csv(output / 'grouped_statistics.csv', rates, ['field', 'value', 'successes', 'failures', 'other', 'evaluated', 'failure_rate'])
    summary = {'generated_at': stamp, 'manifest': str(manifest), 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(), 'status_counts': dict(Counter(row['status'] for row in rows)), 'error_categories': dict(Counter(error_category(row) for row in failures)), 'unique_failed_source_images': len({row['source_image_path'] for row in failures}), 'comparison_bases': dict(Counter(row['comparison_basis'] for row in evidence)), 'contact_sheets': save_sheets(pairs, output), 'notes': ['Extraction failures only; no verified sign labels or recognition accuracy.', 'Failure rates use CREATED/EXISTS and ERROR rows only; unknown dimensions may reflect the failure itself.', 'Geometry groups are descriptive heuristics, not causal findings.', 'Comparisons are deterministic examples, not statistically matched controls.', 'Source images are shown as stored, without EXIF rotation; red boxes may be clipped for display only.']}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return output, summary


def main():
    parser = argparse.ArgumentParser(description='Analyse completed PictoGlyph crop extraction failures without modifying source data.')
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--output', type=Path, help='New report directory; defaults to a timestamped folder beside the manifest')
    args = parser.parse_args()
    output, summary = analyse(args.manifest, args.output)
    print(json.dumps(summary, indent=2))
    print(f'Reports: {output}')


if __name__ == '__main__':
    main()
