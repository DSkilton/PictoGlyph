from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from pictoglyphml.datasets.cohort_audit import SHA, digest, stamp

COLLECTION = 'devanagari-uci'
ARCHIVE = 'overnight-images-batch2/devanagari-uci/devanagari-handwritten-characters.zip'
PUBLISHER_SHA256 = '752e6a2e6b0d1b475375e6a9db937918bbbf7c6b7d137dbe234264029fd3b88d'
MEMBER = re.compile(r'DevanagariHandwrittenCharacterDataset/(Train|Test)/((?:character_[1-9][0-9]*_[a-zA-Z0-9_]+)|(?:digit_[0-9]))/([0-9]+\.png)')


@dataclass(frozen=True, slots=True)
class Character:
    member: str
    source_partition: str
    label: str
    sha256: str


def parse_member(name):
    match = MEMBER.fullmatch(name)
    if not match:
        raise ValueError(f'Unrecognised publisher member: {name}')
    partition, label, _ = match.groups()
    return partition.lower(), label


def read_characters(archive):
    before = stamp(archive)
    if digest(archive) != PUBLISHER_SHA256 or stamp(archive) != before:
        raise ValueError('Archive differs from the exact publisher release')
    records, names = [], set()
    with ZipFile(archive) as source:
        for info in source.infolist():
            if info.is_dir():
                continue
            partition, label = parse_member(info.filename)
            if info.filename in names or not 0 < info.file_size <= 1024 * 1024:
                raise ValueError(f'Ambiguous or unexpected member: {info.filename}')
            names.add(info.filename)
            with source.open(info) as stream:
                sha = hashlib.file_digest(stream, 'sha256').hexdigest()
            records.append(Character(info.filename, partition, label, sha))
    if stamp(archive) != before:
        raise ValueError('Archive changed during inspection')
    counts = Counter((row.source_partition, row.label) for row in records)
    labels = {row.label for row in records}
    if len(records) != 92000 or len(labels) != 46 or any(counts['train', label] != 1700 or counts['test', label] != 300 for label in labels):
        raise ValueError('Archive class/partition counts differ from publisher release')
    return records


def load_registry(registry):
    data = json.loads(registry.read_text(encoding='utf-8'))
    matches = [entry for entry in data['entries'] if entry['collection'] == COLLECTION and entry['path'] == ARCHIVE]
    if len(matches) != 1:
        raise ValueError('Expected exactly one local registry entry')
    entry = matches[0]
    if entry['decision'] != 'APPROVED_LOCAL' or entry['licence'] != 'CC BY 4.0' or entry['sha256'] != PUBLISHER_SHA256 or entry['published_sha256'] != PUBLISHER_SHA256:
        raise ValueError('Local registry does not match verified publisher archive')
    return entry


def reserved_evidence(directory):
    report = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    if report['status'] not in {'RESERVED_HASH_AUDIT_COMPLETE', 'RESERVED_HASH_AUDIT_INCOMPLETE'} or report['training_approved'] is not False:
        raise ValueError('Unexpected reserved audit status')
    counts, errors, hashes = Counter(), Counter(), set()
    with gzip.open(directory / 'reserved-hashes.csv.gz', 'rt', encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['status'] == 'HASHED' and SHA.fullmatch(row['sha256']):
                hashes.add(row['sha256'])
                counts['hashed_occurrences'] += 1
            elif row['status'] == 'UNRESOLVED' and not row['sha256']:
                counts['unresolved'] += 1
                errors[(row['collection'], row['path'], row['error'])] += 1
            else:
                raise ValueError('Invalid reserved audit row')
    if any(counts[key] != report['counts'].get(key, 0) for key in ('hashed_occurrences', 'unresolved')) or len(hashes) != report['distinct_reserved_hashes'] or sum(counts.values()) != report['counts']['reserved_occurrences']:
        raise ValueError('Reserved report and rows disagree')
    if bool(counts['unresolved']) != (report['status'] == 'RESERVED_HASH_AUDIT_INCOMPLETE'):
        raise ValueError('Reserved report completion state disagrees with rows')
    return report, hashes, errors


def plan(records, forbidden, external_aliases, seed):
    by_hash = defaultdict(list)
    for row in records:
        by_hash[row.sha256].append(row)
    results, eligible = {}, defaultdict(list)
    for sha, aliases in sorted(by_hash.items()):
        labels = {row.label for row in aliases}
        tests = [row for row in aliases if row.source_partition == 'test']
        selected = min(tests or aliases, key=lambda row: row.member)
        for row in aliases:
            flags = []
            if len(labels) > 1:
                flags.append('LABEL_CONFLICT')
            if row.source_partition == 'train' and tests:
                flags.append('PUBLISHER_TEST_ALIAS')
            if row.source_partition == 'train' and sha in forbidden:
                flags.append('KNOWN_RESERVED_OR_REVIEW_HASH')
            if sha in external_aliases:
                flags.append('CROSS_COLLECTION_ALIAS_REVIEW')
            if row != selected:
                flags.append('DUPLICATE_OCCURRENCE')
            if flags:
                results[row.member] = (row, 'excluded', '|'.join(flags))
            elif row.source_partition == 'test':
                results[row.member] = (row, 'test', '')
            else:
                eligible[row.label].append(row)
    for label, rows in sorted(eligible.items()):
        ordered = sorted(rows, key=lambda row: hashlib.sha256(f'{seed}:{row.sha256}'.encode()).digest())
        n = min(len(rows) - 1, max(1, round(len(rows) * .10))) if len(rows) > 1 else 0
        for i, row in enumerate(ordered):
            results[row.member] = (row, 'validation' if i < n else 'train', '')
    return [results[row.member] for row in sorted(records, key=lambda row: row.member)]


def scan_aliases(inventory, records, audit):
    before = stamp(inventory)
    if list(before) != audit['inventory_stat'] or inventory.resolve() != Path(audit['inventory']).resolve():
        raise ValueError('Inventory differs from completed historical audit')
    hashes = {row.sha256 for row in records}
    expected = {row.member: row.sha256 for row in records if row.source_partition == 'train'}
    found, aliases, count = set(), set(), 0
    with inventory.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            count += 1
            if row['path'] == ARCHIVE and row['member'] in expected and row['status'] == 'hashed_image':
                if row['sha256'] != expected[row['member']] or row['member'] in found:
                    raise ValueError('Training archive member differs from inventory')
                found.add(row['member'])
            if row['sha256'] in hashes and row['collection'] != 'overnight-images-batch2/devanagari-uci':
                aliases.add(row['sha256'])
            if count % 1_000_000 == 0:
                print(f'Inventory rows inspected: {count:,}', flush=True)
    if stamp(inventory) != before or count != audit['rows_scanned'] or found != set(expected):
        raise ValueError('Inventory changed or publisher training members not fully matched')
    return aliases


def run(root, experiments, audit_directory, reserved_directory, output, seed):
    from pictoglyphml.experiments.multiscript_archives import base

    root, experiments = root.resolve(strict=True), experiments.resolve(strict=True)
    archive = root / ARCHIVE
    if archive.resolve(strict=True) != archive:
        raise ValueError('Redirected archive')
    registry = experiments / 'metadata-rights-20261212-183917-465422/licence-registry-next.json'
    audit_path = audit_directory / 'summary.json'
    evidence_files = [registry, audit_path, reserved_directory / 'summary.json', reserved_directory / 'reserved-hashes.csv.gz']
    fingerprints_before = {str(path): digest(path) for path in evidence_files}
    rights = load_registry(registry)
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    if audit['status'] != 'COHORT_AUDIT_COMPLETE_REVIEW_REQUIRED' or audit['training_approved'] is not False:
        raise ValueError('Expected historical candidate audit')
    report, reserved, errors = reserved_evidence(reserved_directory)
    explicit, fingerprints = base.excluded_hashes(experiments / 'mmm-siglip2-v1', [experiments / 'met-screening-20261210-153315', experiments / 'met-screening-validation-20261211-165027'])
    if fingerprints != audit['exclusion_fingerprints'] or len(explicit) != audit['explicit_exclusion_hashes']:
        raise ValueError('Existing benchmark evidence changed')
    records = read_characters(archive)
    aliases = scan_aliases(experiments / 'library-coverage-20261212-145852/inventory.csv', records, audit)
    planned = plan(records, reserved | explicit, aliases, seed)
    if any(digest(path) != fingerprints_before[str(path)] for path in evidence_files):
        raise ValueError('Review evidence changed during preparation')
    output.mkdir(parents=True, exist_ok=False)
    counts, class_counts, flags = Counter(), Counter(), Counter()
    with gzip.open(output / 'candidate-manifest.csv.gz', 'wt', encoding='utf-8', newline='', compresslevel=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(['collection', 'archive', 'member', 'image_sha256', 'source_label', 'source_partition', 'proposed_partition', 'review_flags', 'training_approved'])
        for row, partition, reason in planned:
            writer.writerow([COLLECTION, ARCHIVE, row.member, row.sha256, row.label, row.source_partition, partition, reason, 'false'])
            counts[partition] += 1
            class_counts[row.label, partition] += 1
            flags.update(reason.split('|') if reason else [])
    with (output / 'class-counts.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['source_label', 'proposed_partition', 'count'])
        writer.writerows((*key, value) for key, value in sorted(class_counts.items()))
    with (output / 'unresolved-reserved-sources.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['collection', 'path', 'error', 'count'])
        writer.writerows((*key, value) for key, value in errors.most_common())
    result = {'status': 'MODERN_CANDIDATES_REVIEW_REQUIRED', 'training_approved': False, 'collection': COLLECTION, 'archive_sha256': PUBLISHER_SHA256, 'source_rights': rights, 'evidence_sha256': fingerprints_before, 'candidate_manifest_sha256': digest(output / 'candidate-manifest.csv.gz'), 'source_images': len(records), 'source_classes': len({row.label for row in records}), 'proposed_partitions': dict(counts), 'flags': dict(flags), 'reserved_audit_status': report['status'], 'unresolved_reserved_occurrences': report['counts'].get('unresolved', 0), 'seed': seed, 'limitations': ['No canonical identity or training approval.', 'Publisher test members never enter train or validation; excluded test occurrences remain recorded.', 'Validation uses deterministic hash-level stratification, not writer-level grouping; writer provenance not established.', 'Exact-byte checks only; no near-duplicate certification or observation generation.', 'Manifest is a candidate archive index, not the training queue release format.']}
    (output / 'summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description='Prepare a review-only Devanagari cohort without extracting images or training.')
    for name in ('root', 'experiments', 'audit', 'reserved', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    run(args.root, args.experiments, args.audit, args.reserved, args.output, args.seed)


if __name__ == '__main__':
    main()
