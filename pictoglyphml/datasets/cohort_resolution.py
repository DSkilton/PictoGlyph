from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from pictoglyphml.datasets.cohort_audit import SHA, digest

COLLECTION = 'old-babylonian-signs'
INVENTORY_COLLECTION = 'scripts/old-babylonian-signs'
ARCHIVE = f'{INVENTORY_COLLECTION}/sign_crops.zip'
EXTRACTED = f'{INVENTORY_COLLECTION}/extracted/sign_crops/'
QUARANTINED_GROUP = 'VAT00705_T'


def flags(row):
    return set(filter(None, row['review_flags'].split('|')))


def resolve_aliases(rows):
    archived = {row['member']: row for row in rows if row['path'] == ARCHIVE and row['member'] and row['status'] == 'hashed_image' and row['collection'] == INVENTORY_COLLECTION}
    unresolved = [row for row in rows if not row['annotation_collection']]
    resolved = 0
    for row in unresolved:
        member = row['path'].removeprefix(EXTRACTED)
        original = archived.get(member)
        if row['path'].startswith(EXTRACTED) and not row['member'] and row['collection'] == INVENTORY_COLLECTION and row['status'] == 'hashed_image' and original and original['sha256'] == row['sha256'] and original['annotation_collection'] == COLLECTION:
            resolved += 1
    return resolved, len(unresolved)


def run(audit, output):
    summary_path = audit / 'summary.json'
    report = json.loads(summary_path.read_text(encoding='utf-8'))
    if report['status'] != 'COHORT_AUDIT_COMPLETE_REVIEW_REQUIRED' or report['training_approved'] is not False:
        raise ValueError('Expected completed unapproved cohort audit')
    sources = [summary_path, audit / 'image-aliases.csv.gz', audit / 'candidate-review.csv.gz']
    evidence = {p.name: digest(p) for p in sources}
    aliases = defaultdict(list)
    with gzip.open(sources[1], 'rt', encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['collection'] == INVENTORY_COLLECTION or row['annotation_collection'] == COLLECTION:
                aliases[row['sha256']].append(row)
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    seen = set()
    with gzip.open(sources[2], 'rt', encoding='utf-8', newline='') as stream, gzip.open(output / 'candidate-resolution.csv.gz', 'wt', encoding='utf-8', newline='', compresslevel=1) as target:
        reader = csv.DictReader(stream)
        writer = csv.DictWriter(target, fieldnames=[*reader.fieldnames, 'remaining_flags', 'resolved_storage_aliases', 'resolution_status'])
        writer.writeheader()
        for row in reader:
            sha = row['sha256']
            if not SHA.fullmatch(sha) or sha in seen or row['training_approved'].casefold() != 'false':
                raise ValueError('Invalid or duplicate candidate')
            seen.add(sha)
            if row['collection'] != COLLECTION:
                continue
            counts['candidate_images'] += 1
            remaining = flags(row)
            records = aliases.pop(sha, [])
            resolved, unresolved = resolve_aliases(records)
            counts['resolved_storage_alias_occurrences'] += resolved
            if len(records) == int(row['audit_occurrences']) and unresolved > 0 and resolved == unresolved:
                remaining.discard('UNRESOLVED_ALIAS_ANNOTATION')
                counts['storage_alias_review_resolved'] += 1
            if row['group_candidate'] == QUARANTINED_GROUP or any(item['group_candidate'] == QUARANTINED_GROUP for item in records):
                remaining.add('QUARANTINED_TABLET')
            if 'LABEL_CONFLICT_CANDIDATE' in remaining:
                counts['label_conflict_candidates'] += 1
            if 'QUARANTINED_TABLET' in remaining:
                counts['quarantined_tablet_images'] += 1
            blocking = remaining - {'EXACT_BYTE_ALIAS', 'MULTIPLE_AUDIT_OCCURRENCES'}
            status = 'REVIEW_REQUIRED' if blocking else 'STORAGE_ALIAS_RESOLVED_PENDING_ELIGIBILITY'
            counts[status] += 1
            writer.writerow({**row, 'remaining_flags': '|'.join(sorted(remaining)), 'resolved_storage_aliases': resolved, 'resolution_status': status})
    if len(seen) != report['queue_records'] or counts['candidate_images'] != report['collections'][COLLECTION]['joined_images'] or aliases:
        raise ValueError('Candidate or alias coverage differs from audit')
    if any(digest(p) != evidence[p.name] for p in sources):
        raise ValueError('Audit input changed during resolution')
    result = {'status': 'CANDIDATE_RESOLUTION_COMPLETE', 'training_approved': False, 'input_sha256': evidence, 'queue_protocol_sha256': report['queue_protocol_sha256'], 'quarantined_group': QUARANTINED_GROUP, 'counts': dict(counts), 'limitations': ['Only exact extracted paths with matching archive members and hashes are resolved.', 'Original flags and source evidence retained. Alias flags are informational only when no unresolved or other blocking flags remain.', 'No canonical identity, rights, near-duplicate or reserved benchmark approval is granted.']}
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.audit.resolve(strict=True), args.output)


if __name__ == '__main__':
    main()
