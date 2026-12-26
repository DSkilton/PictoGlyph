from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

COLLECTION = 'classical-hiragana'
ARCHIVE = 'overnight-images-batch2/classical-hiragana/Jibo-labeled Hentaigana Image Dataset.zip'
ARCHIVE_MD5 = 'fa49df49868436c6bbb2bf3996e62d8c'
ARCHIVE_SHA = '6b719f6961c5ae1dee4911989ddc76eab1665f1f71afcc61b6c553952db7f205'
AUDIT_SHA = '6cba2ec12fa063a2e28ebd1dd27cc19262b388119e02ce3bf0f1fe18fd80c8f3'
RESERVED_SHA = '9bbc90c992a6770231b9646c86e5e9939cc13225363240e1a2af91c3f945f43f'
PARTITIONS = ('train', 'validation', 'test')
FRACTIONS = (.8, .1, .1)
SEED = 17
ATTEMPTS = 512
NAME = re.compile(r'(U\+[0-9A-F]{4,6})_(\d+)_(\d+)_(\d+)_X(\d+)_Y(\d+)')
CODE = re.compile(r'U\+[0-9A-F]{4,6}')
SHA = re.compile(r'[0-9a-f]{64}')
FIELDS = ('id', 'image_path', 'sha256', 'label', 'group', 'partition', 'material', 'representation', 'training_approved', 'sound_unicode', 'variant_unicode', 'source_member', 'source_archive', 'source_url', 'licence')


def digest(path, algorithm='sha256'):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def read_gzip(path):
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream)


def candidates(rows, reserved):
    accepted, seen, excluded = [], set(), Counter()
    for row in rows:
        if row['collection'] != COLLECTION:
            continue
        sha = row['sha256']
        if not SHA.fullmatch(sha) or sha in seen or row['training_approved'].lower() != 'false':
            raise ValueError('Unexpected candidate identity or approval')
        seen.add(sha)
        if row['review_flags'] or row['annotation_status'] != 'PUBLISHER_FOLDER_MATCH_PENDING_ELIGIBILITY' or sha in reserved:
            excluded['flagged_or_reserved'] += 1
            continue
        member = PurePosixPath(row['member'])
        match = NAME.fullmatch(member.stem)
        if len(member.parts) < 3 or member.suffix.lower() != '.jpg' or not match or row['archive'] != ARCHIVE:
            excluded['unverified_member'] += 1
            continue
        sound, group, *_ = match.groups()
        variant = member.parent.name.split(' ', 1)[0]
        if sound != member.parent.parent.name or group != row['group_candidate'] or not CODE.fullmatch(variant) or chr(int(variant[2:], 16)) != row['identity_candidate']:
            excluded['unverified_identity_or_group'] += 1
            continue
        accepted.append(dict(id=f'{COLLECTION}:{sha}', image_path=f'images/{sha[:2]}/{sha}.jpg', sha256=sha, label=f'{COLLECTION}:{variant}', group=f'{COLLECTION}:{group}', partition='', material='unknown', representation='unknown', training_approved='false', sound_unicode=sound, variant_unicode=variant, source_member=row['member'], source_archive=ARCHIVE, source_url='https://doi.org/10.5281/zenodo.18765466', licence='CC BY-SA 4.0'))
    return accepted, excluded


def split(rows, seed=SEED):
    groups = defaultdict(Counter)
    for row in rows:
        groups[row['group']][row['label']] += 1
    if len(groups) < 3:
        raise ValueError('At least three independent manuscript groups required')
    all_classes = set().union(*(set(c) for c in groups.values()))
    sizes = {g: sum(c.values()) for g, c in groups.items()}
    total = len(rows)
    names = sorted(groups)
    rng = random.Random(seed)
    best = None
    for _ in range(ATTEMPTS):
        order = names.copy()
        rng.shuffle(order)
        assigned = {p: [] for p in PARTITIONS}
        for part, fraction in [('validation', .1), ('test', .1)]:
            count = 0
            while len(order) > (2 if part == 'validation' else 1) and (not assigned[part] or count < total * fraction):
                group = order.pop()
                assigned[part].append(group)
                count += sizes[group]
        assigned['train'] = order
        if not all(assigned.values()):
            continue
        classes = {p: set().union(*(set(groups[g]) for g in gs)) for p, gs in assigned.items()}
        if len(classes['train']) < 2 or not classes['train'] & classes['validation'] or not classes['train'] & classes['test']:
            continue
        score = (len(all_classes - classes['train']), sum(abs(sum(sizes[g] for g in assigned[p]) / total - f) for p, f in zip(PARTITIONS, FRACTIONS)), -sum(len(classes[p] & classes['train']) for p in ('validation', 'test')))
        if best is None or score < best[0]:
            best = score, assigned
    if best is None:
        raise ValueError('No usable group-disjoint partition found')
    mapping = {g: p for p, gs in best[1].items() for g in gs}
    for row in rows:
        row['partition'] = mapping[row['group']]
    return best[1]


def prepare(archive, audit, reserved_file, output):
    for path, expected in ((archive, ARCHIVE_SHA), (audit, AUDIT_SHA), (reserved_file, RESERVED_SHA)):
        print(f'Verifying {path}', flush=True)
        if digest(path) != expected:
            raise ValueError(f'SHA-256 mismatch: {path}')
    if digest(archive, 'md5') != ARCHIVE_MD5:
        raise ValueError('Publisher archive MD5 mismatch')
    reserved_rows = list(read_gzip(reserved_file))
    if len(reserved_rows) != 61346 or any(r['status'] != 'HASHED' or not SHA.fullmatch(r['sha256']) for r in reserved_rows):
        raise ValueError('Unexpected reserved audit inventory')
    reserved = {r['sha256'] for r in reserved_rows}
    if len(reserved) != 47744:
        raise ValueError('Unexpected reserved hash count')
    rows, excluded = candidates(read_gzip(audit), reserved)
    groups = split(rows)
    output.mkdir(parents=True, exist_ok=False)
    with ZipFile(archive) as z:
        counts = Counter(i.filename for i in z.infolist())
        for index, row in enumerate(sorted(rows, key=lambda r: r['source_member']), 1):
            member = row['source_member']
            if counts[member] != 1:
                raise ValueError(f'Absent or ambiguous archive member: {member}')
            data = z.read(member)
            if hashlib.sha256(data).hexdigest() != row['sha256']:
                raise ValueError(f'Changed candidate bytes: {member}')
            target = output / row['image_path']
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(data)
            if index % 10000 == 0:
                print(f'Extracted {index:,}/{len(rows):,}', flush=True)
    manifest = output / 'manifest-draft.csv'
    with manifest.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    counts = {p: Counter(r['label'] for r in rows if r['partition'] == p) for p in PARTITIONS}
    with (output / 'class-counts.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('label', *PARTITIONS))
        for label in sorted(set().union(*(set(c) for c in counts.values()))):
            writer.writerow((label, *(counts[p][label] for p in PARTITIONS)))
    report = {'status': 'DRAFT_REVIEW_REQUIRED', 'training_approved': False, 'collection': COLLECTION, 'manifest_sha256': digest(manifest), 'archive_sha256': ARCHIVE_SHA, 'publisher_md5': ARCHIVE_MD5, 'candidate_audit_sha256': AUDIT_SHA, 'reserved_audit_sha256': RESERVED_SHA, 'seed': SEED, 'excluded': dict(excluded), 'counts': {p: sum(counts[p].values()) for p in PARTITIONS}, 'classes': {p: len(counts[p]) for p in PARTITIONS}, 'unsupported_classes': {p: sorted(set(counts[p]) - set(counts['train'])) for p in ('validation', 'test')}, 'groups': groups, 'attribution': ['Michael R. Zeng, Herman Chau, and Paul S. Atkins (2026). Jibo-labeled classical hiragana image dataset. doi:10.5281/zenodo.18765466.', 'Nihon kotenseki kuzushiji deetasetto (from the collection of NIJL and others, processed by CODH), doi:10.20676/00000340'], 'licence': 'CC BY-SA 4.0', 'limitations': ['Publisher variant labels are not independent expert confirmation or canonical database identities.', 'Only unflagged audited candidates with numeric manuscript identifiers and matching filename/folder identity are included.', 'Manuscript-disjoint, not necessarily writer-disjoint. Exact-byte reserved exclusion only. Near-duplicates remain possible.', 'Draft only; no training approval, queue or database changes. Test files extracted for integrity but not evaluated.']}
    (output / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'groups'}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    for name in ('archive', 'audit', 'reserved', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.audit, args.reserved, args.output)


if __name__ == '__main__':
    main()
