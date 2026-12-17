from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

from pictoglyphml.datasets.cohort_audit import SHA, stamp


class ReservedReader:
    def __init__(self, root):
        self.root = root.resolve(strict=True)
        self.archive = None
        self.archive_path = None
        self.archive_stamp = None
        self.members = Counter()

    def close(self):
        if self.archive is not None:
            self.archive.close()
            self.archive = None
            if stamp(self.archive_path) != self.archive_stamp:
                raise ValueError(f'Archive changed: {self.archive_path}')

    def path(self, relative):
        parts = PurePosixPath(relative)
        if not parts.parts or parts.is_absolute() or '..' in parts.parts:
            raise ValueError('Unsafe inventory path')
        path = self.root.joinpath(*parts.parts)
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError('Missing or redirected inventory source')
        return path

    def read(self, row):
        path = self.path(row['path'])
        before = stamp(path)
        size = int(row['bytes'])
        member = row['member']
        if member:
            if path.suffix.casefold() != '.zip':
                raise ValueError('Unsupported reserved container')
            if self.archive is None or self.archive_path != path:
                self.close()
                self.archive = ZipFile(path)
                self.archive_path, self.archive_stamp = path, before
                self.members = Counter(item.filename for item in self.archive.infolist())
            if self.members[member] != 1:
                raise ValueError('Missing or ambiguous ZIP member')
            info = self.archive.getinfo(member)
            if info.is_dir() or info.file_size != size:
                raise ValueError('Reserved member size differs from inventory')
            with self.archive.open(info) as stream:
                sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        else:
            if before[0] != size:
                raise ValueError('Reserved file size differs from inventory')
            with path.open('rb') as stream:
                sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        if stamp(path) != before:
            raise ValueError('Reserved source changed during read')
        if row['sha256'] and sha != row['sha256']:
            raise ValueError('Reserved source checksum changed')
        return sha


def run(root, inventory, audit, output):
    before = stamp(inventory)
    report = json.loads((audit / 'summary.json').read_text(encoding='utf-8'))
    if report['status'] != 'COHORT_AUDIT_COMPLETE_REVIEW_REQUIRED' or report['training_approved'] is not False or list(before) != report['inventory_stat'] or inventory.resolve() != Path(report['inventory']).resolve():
        raise ValueError('Inventory or audit does not match earlier cohort audit')
    candidates = set()
    with gzip.open(audit / 'candidate-review.csv.gz', 'rt', encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if not SHA.fullmatch(row['sha256']) or row['sha256'] in candidates:
                raise ValueError('Invalid candidate hash')
            candidates.add(row['sha256'])
    if len(candidates) != report['queue_records']:
        raise ValueError('Candidate count differs from earlier audit')
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    hashes, overlaps = set(), set()
    reader = ReservedReader(root)
    try:
        with inventory.open(encoding='utf-8-sig', newline='') as stream, gzip.open(output / 'reserved-hashes.csv.gz', 'wt', encoding='utf-8', newline='', compresslevel=1) as target:
            writer = csv.writer(target)
            writer.writerow(['collection', 'path', 'member', 'sha256', 'status', 'error'])
            for row in csv.DictReader(stream):
                counts['inventory_rows'] += 1
                if row['status'] != 'reserved_image':
                    continue
                counts['reserved_occurrences'] += 1
                if not SHA.fullmatch(row['sha256']):
                    counts['previously_unhashed'] += 1
                try:
                    sha = reader.read(row)
                except (OSError, ValueError, KeyError, RuntimeError, NotImplementedError, BadZipFile) as exc:
                    counts['unresolved'] += 1
                    writer.writerow([row['collection'], row['path'], row['member'], '', 'UNRESOLVED', str(exc)])
                else:
                    counts['hashed_occurrences'] += 1
                    hashes.add(sha)
                    if sha in candidates:
                        overlaps.add(sha)
                    writer.writerow([row['collection'], row['path'], row['member'], sha, 'HASHED', ''])
                if counts['reserved_occurrences'] % 5000 == 0:
                    print(f"Reserved occurrences inspected: {counts['reserved_occurrences']:,}", flush=True)
    finally:
        reader.close()
    if stamp(inventory) != before or counts['inventory_rows'] != report['rows_scanned'] or counts['previously_unhashed'] != report['reserved_occurrences_without_sha256']:
        raise ValueError('Inventory changed or totals differ from earlier audit')
    (output / 'candidate-overlap-sha256.txt').write_text(''.join(f'{sha}\n' for sha in sorted(overlaps)), encoding='utf-8')
    result = {'status': 'RESERVED_HASH_AUDIT_INCOMPLETE' if counts['unresolved'] else 'RESERVED_HASH_AUDIT_COMPLETE', 'training_approved': False, 'counts': dict(counts), 'distinct_reserved_hashes': len(hashes), 'distinct_candidate_overlap_hashes': len(overlaps), 'limitations': ['Covers only reserved_image rows from the frozen inventory.', 'Does not certify nested or unsupported archives, near-duplicates, writer groups or rights.', 'Reserved images are hashed, never decoded or embedded.']}
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.inventory, args.audit, args.output)
    if result['status'] != 'RESERVED_HASH_AUDIT_COMPLETE':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
