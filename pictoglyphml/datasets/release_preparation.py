from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from pictoglyphml.datasets.cohort_audit import SHA, digest, stamp
from pictoglyphml.datasets.modern_cohort import ARCHIVE, COLLECTION, PUBLISHER_SHA256, parse_member, reserved_evidence

FIELDS = ('id', 'image_path', 'sha256', 'label', 'group', 'partition', 'material', 'representation', 'training_approved', 'source_collection', 'source_archive', 'source_member', 'source_label', 'source_partition', 'width', 'height', 'group_basis', 'identity_status', 'licence', 'source_url', 'attribution')
PARTITIONS = {'train', 'validation', 'test'}


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked_candidates(modern, recovered):
    manifest = modern / 'candidate-manifest.csv.gz'
    modern_path, recovered_path = modern / 'summary.json', recovered / 'summary.json'
    recovery_hashes = recovered / 'reserved-hashes.csv.gz'
    inputs = {str(p): digest(p) for p in (manifest, modern_path, recovered_path, recovery_hashes)}
    report, recovery = load_json(modern_path), load_json(recovered_path)
    if report['status'] != 'MODERN_CANDIDATES_REVIEW_REQUIRED' or report['training_approved'] is not False or report['collection'] != COLLECTION or report['archive_sha256'] != PUBLISHER_SHA256:
        raise ValueError('Unexpected candidate report')
    if inputs[str(manifest)] != report['candidate_manifest_sha256']:
        raise ValueError('Candidate manifest checksum mismatch')
    if recovery['status'] != 'RESERVED_HASH_AUDIT_COMPLETE' or recovery['training_approved'] is not False or recovery['counts']['unresolved'] or recovery['modern_train_validation_overlap_hashes']:
        raise ValueError('Complete reserved audit with zero modern learning overlaps required')
    for path in (manifest, modern_path):
        if recovery['input_sha256'].get(str(path)) != inputs[str(path)]:
            raise ValueError('Recovery does not cover this candidate release')
    if recovery['reserved_hashes_sha256'] != inputs[str(recovery_hashes)]:
        raise ValueError('Recovered hash file changed')
    for path, expected in report['evidence_sha256'].items():
        if digest(Path(path)) != expected:
            raise ValueError(f'Candidate evidence changed: {path}')
        inputs[path] = expected
    _, forbidden, _ = reserved_evidence(recovered)
    rights = report['source_rights']
    if any(rights.get(k) != v for k, v in {'collection': COLLECTION, 'path': ARCHIVE, 'sha256': PUBLISHER_SHA256, 'published_sha256': PUBLISHER_SHA256, 'decision': 'APPROVED_LOCAL', 'licence': 'CC BY 4.0'}.items()) or not all(rights.get(k) for k in ('source_url', 'attribution', 'approved_by')):
        raise ValueError('Source rights evidence does not match the publisher archive')
    counts, members, hashes, labels, selected = Counter(), set(), set(), set(), []
    with gzip.open(manifest, 'rt', encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            part = row['proposed_partition']
            source_part, label = parse_member(row['member'])
            sha = row['image_sha256']
            if row['collection'] != COLLECTION or row['archive'] != ARCHIVE or row['source_label'] != label or row['source_partition'] != source_part or row['training_approved'] != 'false' or not SHA.fullmatch(sha) or row['member'] in members or part not in PARTITIONS | {'excluded'}:
                raise ValueError('Invalid candidate row')
            members.add(row['member'])
            labels.add(label)
            counts[part] += 1
            if part == 'excluded':
                continue
            if row['review_flags'] or sha in hashes or (source_part == 'test') != (part == 'test') or (part != 'test' and sha in forbidden):
                raise ValueError(f'Flagged, duplicate or reserved learning candidate: {row["member"]}')
            hashes.add(sha)
            selected.append(row)
    if dict(counts) != report['proposed_partitions'] or len(members) != report['source_images'] or len(labels) != report['source_classes'] or not all(counts[p] for p in PARTITIONS):
        raise ValueError('Candidate counts differ from reviewed report')
    return selected, members, rights, inputs


def materialise(archive, selected, members, rights, output):
    counts, class_counts = Counter(), Counter()
    with ZipFile(archive) as source, (output / 'candidate-release.csv').open('w', encoding='utf-8', newline='') as stream:
        infos = [info for info in source.infolist() if not info.is_dir()]
        if len(infos) != len(members) or {info.filename for info in infos} != members:
            raise ValueError('Publisher archive membership changed')
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for i, row in enumerate(selected, 1):
            info = source.getinfo(row['member'])
            if not 0 < info.file_size <= 1024 * 1024:
                raise ValueError('Unexpected image byte count')
            content = source.read(info)
            sha = hashlib.sha256(content).hexdigest()
            if sha != row['image_sha256']:
                raise ValueError(f'Image checksum changed: {info.filename}')
            with Image.open(io.BytesIO(content)) as image:
                if image.format != 'PNG' or image.size != (32, 32):
                    raise ValueError(f'Unexpected source image dimensions or format: {info.filename}')
                image.verify()
            with Image.open(io.BytesIO(content)) as image:
                image.load()
                width, height = image.size
            relative = Path('images') / sha[:2] / f'{sha}.png'
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as file:
                file.write(content)
            label = f'{COLLECTION}:{row["source_label"]}'
            part = row['proposed_partition']
            writer.writerow(dict(id=f'{COLLECTION}:{sha}', image_path=relative.as_posix(), sha256=sha, label=label, group=f'sha256:{sha}', partition=part, material='unknown', representation='handwritten_character', training_approved='false', source_collection=COLLECTION, source_archive=ARCHIVE, source_member=info.filename, source_label=row['source_label'], source_partition=row['source_partition'], width=width, height=height, group_basis='EXACT_IMAGE_HASH_PROXY_NOT_WRITER', identity_status='PUBLISHER_CLASS_PENDING_CANONICAL_REVIEW', licence=rights['licence'], source_url=rights['source_url'], attribution=rights['attribution']))
            counts[part] += 1
            class_counts[label, part] += 1
            if i % 10000 == 0:
                print(f'Materialised {i:,}/{len(selected):,} candidates', flush=True)
    with (output / 'label-review.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['source_label', 'canonical_identity', 'train', 'validation', 'test', 'review_status', 'evidence'])
        for label in sorted({label for label, _ in class_counts}):
            writer.writerow([label, '', *(class_counts[label, p] for p in ('train', 'validation', 'test')), 'PENDING', ''])
    return counts


def run(root, modern, recovered, output):
    root, modern, recovered, output = (Path(p).resolve() for p in (root, modern, recovered, output))
    if output.exists() or output.is_relative_to(root):
        raise ValueError('Use a new output directory outside source data')
    selected, members, rights, inputs = checked_candidates(modern, recovered)
    archive = root / ARCHIVE
    if archive.resolve(strict=True) != archive:
        raise ValueError('Redirected source archive')
    before = stamp(archive)
    if digest(archive) != PUBLISHER_SHA256 or stamp(archive) != before:
        raise ValueError('Publisher archive changed')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.candidate-release-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'release'
        stage.mkdir()
        counts = materialise(archive, selected, members, rights, stage)
        if stamp(archive) != before or any(digest(Path(p)) != sha for p, sha in inputs.items()):
            raise ValueError('Evidence changed during materialisation')
        result = {'status': 'RELEASE_DRAFT_REVIEW_REQUIRED', 'training_approved': False, 'counts': dict(counts), 'archive_sha256': PUBLISHER_SHA256, 'manifest_sha256': digest(stage / 'candidate-release.csv'), 'label_review_sha256': digest(stage / 'label-review.csv'), 'input_sha256': inputs, 'limitations': ['Publisher class labels are namespaced, not canonical database identities.', 'Groups are exact-image hash proxies, not writer identities.', 'No training rights review, canonical observation creation or queue approval.', 'No near-duplicate certification. Known reserved exact hashes checked for learning partitions.']}
        (stage / 'summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if output.exists():
            raise ValueError('Output already exists')
        stage.rename(output)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description='Materialise a review-only modern training release.')
    for name in ('root', 'modern', 'recovered', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.modern, args.recovered, args.output)


if __name__ == '__main__':
    main()
