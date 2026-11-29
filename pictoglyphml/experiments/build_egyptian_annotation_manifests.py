from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path('/mnt/i/PictoGlyph/data/research-datasets')
SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp', '.tif', '.tiff'}
FIELDS = ['dataset', 'annotation_file', 'annotation_sha256', 'record_index', 'line_index', 'sign_index', 'level', 'image_path', 'image_sha256', 'width', 'height', 'orientation', 'declared_width', 'declared_height', 'x1', 'y1', 'x2', 'y2', 'source_label', 'gardiner', 'direction', 'transcription', 'transliteration', 'translation', 'source_split', 'split_group', 'status', 'error', 'raw_annotation']


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
        return digest.hexdigest()


def read_records(path: Path) -> list:
    records = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(records, list):
        raise ValueError(f'Expected JSON array in {path}')
    return records


def locate_unique(root: Path, name: str, predicate) -> Path:
    matches = sorted(p for p in root.rglob(name) if p.is_file() and predicate(p))
    if len(matches) != 1:
        raise ValueError(f'Expected one {name} under {root}; found {len(matches)}: {matches}')
    return matches[0]


def image_info(directory: Path, name: object) -> dict:
    if not isinstance(name, str) or not name or Path(name).name != name or '\\' in name:
        raise ValueError('Invalid image filename')
    path = directory / name
    if path.suffix.lower() not in SUFFIXES or not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError('Invalid image path or unsupported format')
    with Image.open(path) as image:
        width, height = image.size
        orientation = image.getexif().get(274, 1)
        image.load()
    return dict(image_path=str(path.resolve()), image_sha256=sha256(path), width=width, height=height, orientation=orientation)


def base(dataset: str, path: Path, digest: str, index: int, level: str, raw: object) -> dict:
    return dict(dataset=dataset, annotation_file=str(path), annotation_sha256=digest, record_index=index, level=level, status='SOURCE_PROVIDED_UNVERIFIED', error='', raw_annotation=json.dumps(raw, ensure_ascii=False, separators=(',', ':')))


def reject(row: dict, reason: str) -> dict:
    previous = row.get('error', '')
    row.update(status='REVIEW_REQUIRED', error=f'{previous};{reason}' if previous else reason)
    return row


def box_check(row: dict, bbox: object) -> dict:
    keys = ('x1', 'y1', 'x2', 'y2')
    if not isinstance(bbox, dict):
        return reject(row, 'MISSING_BOX')
    row.update({k: bbox.get(k, '') for k in keys})
    values = [bbox.get(k) for k in keys]
    if any(type(v) is not int for v in values):
        return reject(row, 'NON_INTEGER_BOX')
    x1, y1, x2, y2 = values
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        return reject(row, 'INVALID_GEOMETRY')
    if not row.get('width') or not row.get('height'):
        return reject(row, 'IMAGE_UNAVAILABLE')
    if x2 > row['width'] or y2 > row['height']:
        return reject(row, 'OUT_OF_BOUNDS')
    return row


def inherit(row: dict, parent: dict) -> dict:
    for key in ('image_path', 'image_sha256', 'width', 'height', 'orientation', 'declared_width', 'declared_height', 'split_group'):
        row[key] = parent.get(key, '')
    if parent['status'] == 'REVIEW_REQUIRED':
        reject(row, f"PARENT_REVIEW:{parent['error']}")
    return row


def meh_rows(root: Path) -> list[dict]:
    annotation = locate_unique(root, 'annotations.json', lambda p: (p.parent / 'images').is_dir()).resolve()
    digest = sha256(annotation)
    records = read_records(annotation)
    names = Counter(p.get('image_name') for p in records if isinstance(p, dict) and isinstance(p.get('image_name'), str))
    rows = []
    for i, record in enumerate(records):
        page = base('MEH', annotation, digest, i, 'page', record)
        rows.append(page)
        if not isinstance(record, dict):
            reject(page, 'INVALID_PAGE_RECORD')
            continue
        name = record.get('image_name')
        page.update(declared_width=record.get('original_width', ''), declared_height=record.get('original_height', ''))
        try:
            info = image_info(annotation.parent / 'images', name)
            orientation = info['orientation']
            page.update(info, split_group=f"MEH:page:{name}")
            if orientation != 1:
                reject(page, 'EXIF_ORIENTATION_REVIEW')
            elif (page['declared_width'], page['declared_height']) != (page['width'], page['height']):
                reject(page, 'DECLARED_DIMENSIONS_MISMATCH')
            elif names[name] > 1:
                reject(page, 'DUPLICATE_PAGE_KEY')
        except (OSError, ValueError) as exc:
            reject(page, f'IMAGE_ERROR:{exc}')
        lines = record.get('lines')
        if not isinstance(lines, list):
            reject(page, 'INVALID_LINES')
            continue
        for j, line in enumerate(lines):
            item = inherit(base('MEH', annotation, digest, i, 'line', line), page)
            item['line_index'] = j
            rows.append(item)
            if not isinstance(line, dict):
                reject(item, 'INVALID_LINE_RECORD')
                continue
            item.update(source_label=line.get('label', ''), direction=line.get('direction', ''))
            box_check(item, line.get('bbox'))
            signs = line.get('hieroglyphs')
            if not isinstance(signs, list):
                reject(item, 'INVALID_HIEROGLYPHS')
                continue
            for k, sign in enumerate(signs):
                glyph = inherit(base('MEH', annotation, digest, i, 'sign', sign), item)
                glyph.update(line_index=j, sign_index=k, direction=item['direction'])
                rows.append(glyph)
                if not isinstance(sign, dict):
                    reject(glyph, 'INVALID_SIGN_RECORD')
                    continue
                glyph.update(source_label=sign.get('label', ''), gardiner=sign.get('text', ''))
                box_check(glyph, sign)
                if not isinstance(glyph['gardiner'], str) or not glyph['gardiner'].strip():
                    reject(glyph, 'MISSING_GARDINER_LABEL')
                elif glyph['source_label'] != 'Hieroglyph':
                    reject(glyph, 'NON_HIEROGLYPH_ANNOTATION')
    return rows


def mummy_rows(root: Path) -> list[dict]:
    rows = []
    for level in ('clauses', 'paragraphs'):
        for split in ('train', 'test'):
            annotation = locate_unique(root, f'{split}_labels.json', lambda p: p.parent.name == 'labels' and p.parent.parent.name == level and (p.parent.parent / 'images').is_dir()).resolve()
            digest = sha256(annotation)
            records = read_records(annotation)
            names = Counter(r.get('file_name') for r in records if isinstance(r, dict) and isinstance(r.get('file_name'), str))
            for i, record in enumerate(records):
                row = base('MuMMy', annotation, digest, i, level, record)
                row['source_split'] = split
                rows.append(row)
                if not isinstance(record, dict):
                    reject(row, 'INVALID_SEQUENCE_RECORD')
                    continue
                name = record.get('file_name')
                row.update(gardiner=record.get('gardiner', ''), transliteration=record.get('transliteration', ''), translation=record.get('translation', ''))
                try:
                    info = image_info(annotation.parent.parent / 'images', name)
                    orientation = info['orientation']
                    row.update(info)
                    if orientation != 1:
                        reject(row, 'EXIF_ORIENTATION_REVIEW')
                    elif names[name] > 1:
                        reject(row, 'DUPLICATE_SEQUENCE_KEY')
                except (OSError, ValueError) as exc:
                    reject(row, f'IMAGE_ERROR:{exc}')
                if any(not isinstance(row[key], str) or not row[key].strip() for key in ('gardiner', 'transliteration', 'translation')):
                    reject(row, 'MISSING_SEQUENCE_FIELD')
    splits = {}
    for row in rows:
        if row.get('image_sha256'):
            splits.setdefault(row['image_sha256'], set()).add(row['source_split'])
    for row in rows:
        if len(splits.get(row.get('image_sha256'), set())) > 1:
            reject(row, 'EXACT_IMAGE_CROSS_SPLIT')
    return rows


def build(root: Path, output: Path) -> dict:
    sources = root / 'scripts'
    if output.resolve().is_relative_to(sources.resolve()):
        raise ValueError('Output must be outside the source datasets')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    datasets = {'meh': meh_rows(sources / 'egyptian-meh' / 'extracted'), 'mummy': mummy_rows(sources / 'egyptian-mummy' / 'extracted')}
    output.mkdir(parents=True)
    summary = {}
    for key, rows in datasets.items():
        for name, records in ((f'{key}_manifest.csv', rows), (f'{key}_review.csv', [r for r in rows if r['status'] == 'REVIEW_REQUIRED'])):
            with (output / name).open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, FIELDS, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(records)
        summary[key] = dict(level_counts=dict(Counter(r['level'] for r in rows)), statuses=dict(Counter(r['status'] for r in rows)), review_reasons=dict(Counter(r['error'] for r in rows if r['error'])), unique_image_checksums=len({r['image_sha256'] for r in rows if r.get('image_sha256')}))
    summary['note'] = 'Source labels and coordinates are unverified. No images changed, no crops generated, no training approval. MEH groups are page-level only; MuMMy source splits retained, document and cross-dataset leakage not established.'
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description='Read-only MEH and MuMMy annotation inventory')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.root, args.output), indent=2))


if __name__ == '__main__':
    main()
