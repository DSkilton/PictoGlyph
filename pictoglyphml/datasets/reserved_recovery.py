from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from pictoglyphml.datasets.cohort_audit import SHA, digest, stamp
from pictoglyphml.datasets.reserved_audit import ReservedReader
from pictoglyphml.datasets.modern_cohort import reserved_evidence

FIELDS = ('collection', 'path', 'member', 'sha256', 'status', 'error')
KEY = FIELDS[:3]


def key(row):
    return tuple(row[field] for field in KEY)


def read_csv(path):
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream)


def recover_tar(path, targets):
    before = stamp(path)
    seen, results = Counter(), {}
    for name in targets:
        parts = PurePosixPath(name)
        if not parts.parts or parts.is_absolute() or '..' in parts.parts:
            raise ValueError(f'Unsafe member: {name}')
    with tarfile.open(path, 'r|gz') as archive:
        for info in archive:
            if info.name not in targets:
                continue
            seen[info.name] += 1
            size, expected = targets[info.name]
            if seen[info.name] != 1:
                results[info.name] = ('', 'Ambiguous TAR member')
                continue
            if not info.isfile() or info.size != size:
                results[info.name] = ('', 'TAR member type or size differs from inventory')
                continue
            with archive.extractfile(info) as stream:
                sha = hashlib.file_digest(stream, 'sha256').hexdigest()
            results[info.name] = (sha, '') if not expected or expected == sha else ('', 'TAR member checksum differs from inventory')
            if len(results) % 2000 == 0:
                print(f'TAR targets inspected: {len(results):,}/{len(targets):,}', flush=True)
    if stamp(path) != before:
        raise ValueError('TAR archive changed during reading')
    return {name: results.get(name, ('', 'Missing exact TAR member')) for name in targets}


def run(root, inventory, audit, previous, modern, output):
    report_path = audit / 'summary.json'
    previous_paths = [previous / 'summary.json', previous / 'reserved-hashes.csv.gz']
    manifest = modern / 'candidate-manifest.csv.gz'
    modern_path = modern / 'summary.json'
    evidence = [report_path, *previous_paths, manifest, modern_path, audit / 'candidate-review.csv.gz']
    fingerprints = {str(p): digest(p) for p in evidence}
    modern_report = json.loads(modern_path.read_text(encoding='utf-8'))
    for path in [report_path, *previous_paths]:
        if modern_report['evidence_sha256'].get(str(path)) != fingerprints[str(path)]:
            raise ValueError(f'Evidence does not match modern candidate preparation: {path}')
    if modern_report['candidate_manifest_sha256'] != fingerprints[str(manifest)]:
        raise ValueError('Modern candidate manifest changed')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    old, _, _ = reserved_evidence(previous)
    before = stamp(inventory)
    if list(before) != report['inventory_stat'] or inventory.resolve() != Path(report['inventory']).resolve():
        raise ValueError('Inventory differs from earlier audit')
    rows = list(read_csv(previous_paths[1]))
    old_keys = Counter(key(row) for row in rows)
    if any(count != 1 for count in old_keys.values()):
        raise ValueError('Duplicate reserved occurrence keys require separate review')
    pending = {key(row): row for row in rows if row['status'] == 'UNRESOLVED'}
    targets, inventory_keys = defaultdict(dict), Counter()
    scanned = 0
    with inventory.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            scanned += 1
            if row['status'] != 'reserved_image':
                continue
            k = key(row)
            inventory_keys[k] += 1
            if k in pending:
                collection, path, member = k
                if not path.endswith('.tar.gz') or not member or pending[k]['error'] != 'Unsupported reserved container':
                    raise ValueError(f'Unsupported recovery target: {k}')
                targets[path][member] = (int(row['bytes']), row['sha256'])
    if inventory_keys != old_keys or scanned != report['rows_scanned'] or stamp(inventory) != before:
        raise ValueError('Reserved inventory differs from previous report')
    reader = ReservedReader(root)
    recovered = {}
    archive_stamps = {}
    for relative, members in sorted(targets.items()):
        path = reader.path(relative)
        archive_stamps[path] = stamp(path)
        print(f'Streaming {relative}: {len(members):,} targets', flush=True)
        recovered[relative] = recover_tar(path, members)
    for row in rows:
        if key(row) in pending:
            sha, error = recovered[row['path']][row['member']]
            row.update(sha256=sha, status='HASHED' if sha else 'UNRESOLVED', error=error)
    hashes = {row['sha256'] for row in rows if row['status'] == 'HASHED'}
    historical = {row['sha256'] for row in read_csv(audit / 'candidate-review.csv.gz')}
    if len(historical) != report['queue_records'] or any(not SHA.fullmatch(sha) for sha in historical):
        raise ValueError('Invalid historical candidate hashes')
    modern_rows = list(read_csv(manifest))
    if len(modern_rows) != modern_report['source_images'] or any(not SHA.fullmatch(row['image_sha256']) for row in modern_rows):
        raise ValueError('Invalid modern candidate manifest')
    modern_overlap = {row['image_sha256'] for row in modern_rows if row['proposed_partition'] in ('train', 'validation') and row['image_sha256'] in hashes}
    counts = dict(old['counts'])
    counts['hashed_occurrences'] = sum(row['status'] == 'HASHED' for row in rows)
    counts['unresolved'] = len(rows) - counts['hashed_occurrences']
    if any(digest(p) != fingerprints[str(p)] for p in evidence) or stamp(inventory) != before or any(stamp(p) != value for p, value in archive_stamps.items()):
        raise ValueError('Input evidence changed during recovery')
    output.mkdir(parents=True, exist_ok=False)
    with gzip.open(output / 'reserved-hashes.csv.gz', 'wt', encoding='utf-8', newline='', compresslevel=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    overlaps = historical & hashes
    for name, values in [('candidate-overlap-sha256.txt', overlaps), ('modern-train-validation-overlap-sha256.txt', modern_overlap)]:
        (output / name).write_text(''.join(f'{sha}\n' for sha in sorted(values)), encoding='utf-8')
    result = {'status': 'RESERVED_HASH_AUDIT_INCOMPLETE' if counts['unresolved'] else 'RESERVED_HASH_AUDIT_COMPLETE', 'training_approved': False, 'counts': counts, 'distinct_reserved_hashes': len(hashes), 'distinct_candidate_overlap_hashes': len(overlaps), 'modern_train_validation_overlap_hashes': len(modern_overlap), 'recovered_occurrences': len(pending) - counts['unresolved'], 'input_sha256': fingerprints, 'reserved_hashes_sha256': digest(output / 'reserved-hashes.csv.gz'), 'limitations': ['Only frozen inventory reserved_image rows; previously hashed bytes are reused from pinned audit evidence, not re-read.', 'Exact-byte checks only; nested unsupported sources, near-duplicates, rights and writer provenance are not certified.', 'No extraction, decoding, embedding or training approval.']}
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ('root', 'inventory', 'audit', 'previous', 'modern', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.inventory, args.audit, args.previous, args.modern, args.output)
    if result['counts']['unresolved']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
