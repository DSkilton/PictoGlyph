from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

COLLECTIONS = ('old-babylonian-signs', 'classical-hiragana')
SHA = re.compile(r'[0-9a-f]{64}')
RESERVED = frozenset('test tests testing val valid validation dev eval evaluation holdout heldout benchmark validating testset validset valset devset evaluationset'.split())
EXPECTED_STATUSES = {'old-babylonian-signs': 'PREFERRED_LABEL_MATCH_PENDING_REVIEW', 'classical-hiragana': 'PUBLISHER_FOLDER_MATCH_PENDING_ELIGIBILITY'}


def stamp(path):
    info = path.stat()
    return (info.st_size, info.st_mtime_ns)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def reserved(*parts):
    return any(RESERVED.intersection(re.split(r'[^a-z0-9]+', part.casefold())) for part in parts)


@dataclass(frozen=True, slots=True)
class Annotation:
    collection: str
    identity: str
    group: str
    status: str
    occurrence: str
    representation: str

    @classmethod
    def from_row(cls, row):
        return cls(row['collection'], row['identity_candidate'], row['group_family_candidate'] or row['group_candidate'], row['status'], row['occurrence_candidate'], row['representation'])


@dataclass(slots=True)
class Candidate:
    annotation: Annotation
    archive: str
    member: str
    occurrences: int = 0
    own_matches: int = 0
    flags: set[str] = field(default_factory=set)

    def inspect_alias(self, row, annotation):
        self.occurrences += 1
        exact = (row['path'], row['member']) == (self.archive, self.member)
        if exact and row['status'] == 'hashed_image':
            self.own_matches += 1
        if row['status'] != 'hashed_image' or reserved(row['path'], row['member']):
            self.flags.add('RESERVED_OR_NONSTANDARD_AUDIT_ALIAS')
        if not exact:
            self.flags.add('EXACT_BYTE_ALIAS')
        if row['collection'] != '/'.join(self.archive.split('/')[:2]):
            self.flags.add('CROSS_INVENTORY_COLLECTION_ALIAS')
        if annotation is None:
            self.flags.add('UNRESOLVED_ALIAS_ANNOTATION')
            return
        if annotation.collection != self.annotation.collection:
            self.flags.add('CROSS_COLLECTION_ALIAS')
        if annotation.identity and self.annotation.identity and (annotation.collection, annotation.identity) != (self.annotation.collection, self.annotation.identity):
            self.flags.add('LABEL_CONFLICT_CANDIDATE')
        if annotation.group and self.annotation.group and (annotation.collection, annotation.group) != (self.annotation.collection, self.annotation.group):
            self.flags.add('GROUP_CONFLICT_CANDIDATE')
        if not annotation.identity or not annotation.group or annotation.status != EXPECTED_STATUSES.get(annotation.collection):
            self.flags.add('ALIAS_ANNOTATION_REVIEW')


def load_join(directory):
    summary = json.loads((directory / 'summary.json').read_text())
    if summary.get('status') != 'EXPLORATORY_JOIN_COMPLETE' or summary.get('training_approved') is not False or summary.get('unmatched_queue_records') != 0:
        raise ValueError('Expected completed exploratory join')
    annotations, candidates, evidence = {}, {}, {}
    for collection in COLLECTIONS:
        path = directory / f'{collection}-embedding-join.csv.gz'
        before = stamp(path)
        count = matched = 0
        with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream):
                if row['collection'] != collection or row['training_approved'].casefold() != 'false':
                    raise ValueError('Unexpected source or approval state')
                key = (row['archive'], row['member'])
                annotation = Annotation.from_row(row)
                if key in annotations:
                    raise ValueError(f'Duplicate annotation path: {key}')
                annotations[key] = annotation
                count += 1
                if row['embedding_join_status'] == 'MATCHED_EXPLORATORY_ONLY':
                    sha = row['image_sha256']
                    if not SHA.fullmatch(sha) or sha in candidates or row['embedding_protocol_sha256'] != summary['queue_protocol_sha256'] or row['rights_status'] != 'LOCAL_INFERENCE_ONLY':
                        raise ValueError('Invalid joined embedding identity or scope')
                    candidates[sha] = Candidate(annotation, *key)
                    matched += 1
                elif row['embedding_join_status'] != 'NO_EXACT_MEMBER_MATCH':
                    raise ValueError('Unknown join status')
        expected = summary['collections'][collection]
        if (count, matched) != (expected['annotation_rows'], expected['matched_embeddings']) or stamp(path) != before:
            raise ValueError('Annotation file changed or has inconsistent totals')
        evidence[path.name] = digest(path)
        if stamp(path) != before:
            raise ValueError('Annotation file changed during fingerprinting')
    if len(candidates) != summary['queue_records']:
        raise ValueError('Queue record count mismatch')
    return summary, annotations, candidates, evidence


def validate_queue(queue, summary, candidates):
    with closing(sqlite3.connect(queue.resolve(strict=True).as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        protocol = json.loads(db.execute('SELECT value FROM config WHERE id=1').fetchone()[0])
        if hashlib.sha256(canonical(protocol).encode()).hexdigest() != summary['queue_protocol_sha256']:
            raise ValueError('Queue protocol differs from joined annotations')
        count = 0
        for sha, metadata in db.execute('SELECT sha, metadata FROM records'):
            item = candidates.get(sha)
            row = json.loads(metadata)
            if item is None or (row['path'], row['archive_member_or_row'], row['collection'], row['image_sha256']) != (item.archive, item.member, item.annotation.collection, sha) or row.get('training_approved') is not False or row.get('rights_status') != 'LOCAL_INFERENCE_ONLY':
                raise ValueError('Queue metadata differs from joined annotation')
            count += 1
        if count != len(candidates):
            raise ValueError('Queue count differs from joined annotations')
    return protocol


def scan_inventory(inventory, annotations, candidates, alias_output):
    before = stamp(inventory)
    rows = 0
    unhashed_reserved = 0
    with inventory.open(encoding='utf-8-sig', newline='') as stream, gzip.open(alias_output, 'wt', encoding='utf-8', newline='', compresslevel=1) as target:
        reader = csv.DictReader(stream)
        required = {'collection', 'path', 'member', 'status', 'sha256'}
        if not required <= set(reader.fieldnames or []):
            raise ValueError('Unexpected library inventory schema')
        writer = csv.writer(target)
        writer.writerow(['sha256', 'collection', 'path', 'member', 'status', 'annotation_collection', 'identity_candidate', 'group_candidate', 'annotation_status'])
        for row in reader:
            rows += 1
            sha = row['sha256']
            if row['status'] == 'hashed_image' and not SHA.fullmatch(sha):
                raise ValueError('Invalid inventory hash')
            if row['status'] == 'reserved_image' and not SHA.fullmatch(sha):
                unhashed_reserved += 1
            candidate = candidates.get(sha)
            if candidate is not None:
                annotation = annotations.get((row['path'], row['member']))
                candidate.inspect_alias(row, annotation)
                writer.writerow([sha, row['collection'], row['path'], row['member'], row['status'], annotation.collection if annotation else '', annotation.identity if annotation else '', annotation.group if annotation else '', annotation.status if annotation else ''])
            if rows % 1_000_000 == 0:
                print(f'Audit rows inspected: {rows:,}', flush=True)
    if stamp(inventory) != before:
        raise ValueError('Library inventory changed during scan')
    return {'rows_scanned': rows, 'inventory_stat': list(before), 'reserved_occurrences_without_sha256': unhashed_reserved}


def write_results(candidates, forbidden, output):
    counts = {collection: Counter() for collection in COLLECTIONS}
    labels, groups = Counter(), Counter()
    with gzip.open(output / 'candidate-review.csv.gz', 'wt', encoding='utf-8', newline='', compresslevel=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(['sha256', 'collection', 'archive', 'member', 'identity_candidate', 'group_candidate', 'annotation_status', 'audit_occurrences', 'review_flags', 'training_approved'])
        for sha, item in sorted(candidates.items()):
            ann = item.annotation
            flags = item.flags
            if item.own_matches != 1:
                flags.add('MISSING_OR_DUPLICATE_EXACT_AUDIT_MEMBER')
            if sha in forbidden:
                flags.add('EXPLICIT_BENCHMARK_OR_REVIEW_EXCLUSION')
            if ann.status != EXPECTED_STATUSES[ann.collection] or not ann.identity or not ann.group:
                flags.add('PRIMARY_ANNOTATION_REVIEW')
            if item.occurrences > 1:
                flags.add('MULTIPLE_AUDIT_OCCURRENCES')
            counter = counts[ann.collection]
            counter['joined_images'] += 1
            counter.update(flags)
            if not flags:
                counter['no_detected_flags'] += 1
            if ann.identity and ann.group:
                labels[(ann.collection, ann.identity)] += 1
                groups[(ann.collection, ann.group)] += 1
            writer.writerow([sha, ann.collection, item.archive, item.member, ann.identity, ann.group, ann.status, item.occurrences, '|'.join(sorted(flags)), 'false'])
    for name, values, column in [('candidate-class-counts.csv', labels, 'identity_candidate'), ('candidate-group-counts.csv', groups, 'group_candidate')]:
        with (output / name).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['collection', column, 'candidate_images'])
            writer.writerows((*key, value) for key, value in sorted(values.items()))
    return {k: dict(v) for k, v in counts.items()}


def run(join, inventory, queue, output, forbidden, fingerprints):
    summary, annotations, candidates, evidence = load_join(join)
    protocol = validate_queue(queue, summary, candidates)
    if protocol.get('fingerprints') != fingerprints:
        raise ValueError('Reserved benchmark/review fingerprints differ from original queue')
    output.mkdir(parents=True, exist_ok=False)
    scan = scan_inventory(inventory, annotations, candidates, output / 'image-aliases.csv.gz')
    counts = write_results(candidates, forbidden, output)
    report = {'status': 'COHORT_AUDIT_COMPLETE_REVIEW_REQUIRED', 'training_approved': False, 'queue_records': len(candidates), 'queue_protocol_sha256': summary['queue_protocol_sha256'], 'annotation_sha256': evidence, 'inventory': str(inventory), **scan, 'explicit_exclusion_hashes': len(forbidden), 'exclusion_fingerprints': fingerprints, 'collections': counts, 'limitations': ['Exact byte equality only; near-duplicates, unhashed reserved records, original labels and rights require separate review.', 'Unknown aliases are not automatically conflicting labels. Duplicate copies can be resolved without discarding the source.', 'Flags are overlapping counts, not mutually exclusive. No flags does not mean approved.', 'Candidate class/group counts include flagged records with nonempty identity/group. No split or observation approval is created.']}
    (output / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description='Read-only candidate audit; writes reports only.')
    parser.add_argument('--join', type=Path, required=True)
    parser.add_argument('--experiments', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from pictoglyphml.experiments.pg_multiscript_archives import base
    exp = args.experiments.resolve(strict=True)
    forbidden, fingerprints = base.excluded_hashes(exp / 'mmm-siglip2-v1', [exp / 'met-screening-20261210-153315', exp / 'met-screening-validation-20261211-165027'])
    run(args.join, exp / 'library-coverage-20261212-145852/inventory.csv', exp / 'eligible-embeddings-local-ancient-v1/queue.sqlite3', args.output, forbidden, fingerprints)


if __name__ == '__main__':
    main()
