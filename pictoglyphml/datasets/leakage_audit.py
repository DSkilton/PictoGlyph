from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PARTITIONS = ('train', 'validation', 'test')
DEVELOPMENT = ('train', 'validation')
SHA = re.compile(r'[0-9a-f]{64}')
CONTEXT_FEATURES = ('material', 'representation', 'region', 'period', 'date_start', 'date_end')
CONTEXT_COLUMNS = {'id', 'sha256', *CONTEXT_FEATURES, 'reviewer', 'evidence'}
RESERVED_SHA = '9bbc90c992a6770231b9646c86e5e9939cc13225363240e1a2af91c3f945f43f'


@dataclass(frozen=True)
class ReleaseSpec:
    name: str
    sha256: str


RELEASES = (ReleaseSpec('modern-v1-approved', '2d51efc1b185310e15e490f287ca15c78d462ffca9d67d81d4bbf681e92347eb'), ReleaseSpec('hiragana-v1-approved', 'a74c9130ce7179cc1406bd6315d7d6cb148aa4914b560cd1e32529fd658907c7'))


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Release:
    def __init__(self, path, spec):
        self.spec, self.path = spec, Path(path)
        require(digest(self.path) == spec.sha256, f'{spec.name}: frozen manifest hash mismatch')
        self.rows, self.hashes, self.groups, self.sources = {}, {}, {}, {}
        self.counts = Counter()
        self.issues = Counter()
        self.train_counts = Counter()
        with self.path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            require({'id', 'sha256', 'group', 'partition', 'label', 'training_approved', 'source_member', 'source_archive'} <= set(reader.fieldnames or ()), f'{spec.name}: missing manifest columns')
            for row in reader:
                identifier, sha, group, part = (row[k] for k in ('id', 'sha256', 'group', 'partition'))
                require(identifier and group and SHA.fullmatch(sha) and part in PARTITIONS and row['training_approved'].lower() == 'true', f'{spec.name}: invalid manifest identity')
                self.counts[part] += 1
                if identifier in self.rows:
                    self.issues['duplicate_ids'] += 1
                if sha in self.hashes:
                    self.issues['duplicate_hashes'] += 1
                    if self.hashes[sha] != part:
                        self.issues['cross_partition_hashes'] += 1
                if self.groups.setdefault(group, part) != part:
                    self.issues['cross_partition_groups'] += 1
                source = (row['source_archive'], row['source_member'])
                if all(source):
                    if self.sources.setdefault(source, part) != part:
                        self.issues['cross_partition_source_members'] += 1
                else:
                    self.issues['missing_source_identity'] += 1
                self.rows[identifier] = (sha, group, part)
                self.hashes[sha] = part
                if part == 'train':
                    require(bool(row['label']), 'Missing training label')
                    self.train_counts[group, row['label']] += 1
        require(all(self.counts[p] for p in PARTITIONS), f'{spec.name}: incomplete partition coverage')
        require(digest(self.path) == spec.sha256, f'{spec.name}: manifest changed during audit')

    def summary(self):
        return {'manifest_sha256': self.spec.sha256, 'counts': dict(self.counts), 'group_counts': dict(Counter(self.groups.values())), 'issues': dict(self.issues)}


def reserved_audit(path, expected, releases):
    require(digest(path) == expected, 'Reserved inventory checksum mismatch')
    hashes = set()
    count = 0
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            require(row['status'] == 'HASHED' and SHA.fullmatch(row['sha256']), 'Unresolved reserved inventory entry')
            hashes.add(row['sha256'])
            count += 1
    require(count > 0 and digest(path) == expected, 'Empty or changed reserved inventory')
    return {'sha256': expected, 'occurrences': count, 'distinct_hashes': len(hashes), 'development_overlaps': {r.spec.name: sum(r.hashes.get(h) in DEVELOPMENT for h in hashes) for r in releases}}


def context_audit(path, release):
    sha = digest(path)
    seen, by_group, counts = set(), {}, Counter()
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        require(set(reader.fieldnames or ()) == CONTEXT_COLUMNS and len(reader.fieldnames) == len(CONTEXT_COLUMNS), 'Unexpected context columns; use explicit metadata feature allowlist')
        for row in reader:
            identifier = row['id']
            record = release.rows.get(identifier)
            require(record is not None and record[2] in DEVELOPMENT and record[0] == row['sha256'] and identifier not in seen, 'Unknown, duplicate, test or hash-mismatched context identity')
            require(row['reviewer'].strip() and row['evidence'].strip(), 'Missing context provenance')
            signature = tuple(row[f].strip() for f in CONTEXT_FEATURES)
            require(by_group.setdefault(record[1], signature) == signature, 'Conflicting document-level context')
            seen.add(identifier)
            counts[record[2]] += 1
    require(digest(path) == sha, 'Context changed during audit')
    return {'sha256': sha, 'rows': dict(counts), 'documents': len(by_group), 'missing_development_rows': sum(release.counts[p] - counts[p] for p in DEVELOPMENT), 'allowed_predictive_fields': list(CONTEXT_FEATURES), 'provenance_only_fields': ['id', 'sha256', 'reviewer', 'evidence']}


def graph_audit(path, release):
    documents, label_nodes, actual, seen = {}, {}, {}, set()
    with sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True) as db:
        db.execute('BEGIN')
        for node_id, kind, raw in db.execute("SELECT id,kind,properties FROM node WHERE kind IN ('Manuscript','ObservationReference','PublisherLabel')"):
            p = json.loads(raw)
            require(p.get('release_sha256') == release.spec.sha256, 'Unexpected graph release')
            if kind == 'Manuscript':
                group = p['group']
                require(group in release.groups and release.groups[group] in DEVELOPMENT and p['partition'] == release.groups[group] and group not in documents.values(), 'Invalid or held-out graph document')
                documents[node_id] = group
            elif kind == 'ObservationReference':
                identifier = p['record_id']
                record = release.rows.get(identifier)
                require(record is not None and record[2] in DEVELOPMENT and p['partition'] == record[2] and p['crop_sha256'] == record[0] and identifier not in seen, 'Invalid or held-out graph observation')
                seen.add(identifier)
            else:
                label_nodes[node_id] = p['label']
        require(set(documents.values()) == {g for g, p in release.groups.items() if p in DEVELOPMENT}, 'Incomplete development manuscript graph')
        for source, target, raw in db.execute("SELECT source,target,properties FROM edge WHERE relation='TRAIN_LABEL_FREQUENCY'"):
            group, label = documents.get(source), label_nodes.get(target)
            p = json.loads(raw)
            require(group is not None and label is not None and release.groups[group] == 'train' and p.get('partition') == 'train', 'Non-training or invalid frequency edge')
            key = group, label
            require(key not in actual and type(p.get('count')) is int and p['count'] > 0, 'Invalid frequency count')
            actual[key] = p['count']
        require(actual == release.train_counts, 'Graph frequencies differ from training manifest')
        counts = dict(db.execute('SELECT relation,COUNT(*) FROM edge GROUP BY relation'))
    return {'observation_references': len(seen), 'train_frequency_edges_verified': len(actual), 'edge_counts': counts, 'warning': 'This is a mixed evaluation/evidence graph, not an unrestricted predictive graph. Use only explicitly allowed training-derived relationships.'}


def audit(root, context, graph, reserved, output, specs=RELEASES, reserved_sha=RESERVED_SHA):
    root, output = Path(root).resolve(), Path(output).resolve()
    require(output.is_relative_to(root / 'annotations'), 'Audit output must be under research annotations')
    releases = [Release(root / 'releases' / spec.name / 'manifest.csv', spec) for spec in specs]
    require(len(releases) == 2, 'Expected modern and historical releases')
    modern, historical = releases
    overlap = Counter((modern.hashes[h], historical.hashes[h]) for h in modern.hashes.keys() & historical.hashes.keys())
    cross_source = Counter((modern.sources[s], historical.sources[s]) for s in modern.sources.keys() & historical.sources.keys())
    reserve = reserved_audit(reserved, reserved_sha, releases)
    result = {'releases': {r.spec.name: r.summary() for r in releases}, 'cross_release_hash_overlaps': {':'.join(k): v for k, v in overlap.items()}, 'cross_release_source_member_overlaps': {':'.join(k): v for k, v in cross_source.items()}, 'reserved': reserve, 'context': context_audit(context, historical), 'graph': graph_audit(graph, historical), 'test_images_read': 0, 'test_predictions_computed': 0, 'limitations': ['Test manifest identities/hashes checked structurally; no test images or outcomes read or reported.', 'Exact source-member matching cannot detect catalogue aliases or shared writers.', 'No image rehash, perceptual screening, pretraining contamination assessment, or proof that arbitrary model code obeys the feature allowlist.', 'Graph evaluation and prediction edges must not be used as unrestricted training features.']}
    clean = not (any(r.issues for r in releases) or overlap or cross_source or any(reserve['development_overlaps'].values()))
    result['status'] = 'STRUCTURAL_CHECKS_PASSED' if clean else 'REVIEW_REQUIRED'
    output.mkdir(parents=True, exist_ok=False)
    (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    print(f'Leakage audit report: {output}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description='Read-only structural audit of frozen PictoGlyph releases and graph evidence')
    for name in ('root', 'context', 'graph', 'reserved', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.context, args.graph, args.reserved, args.output)
    if result['status'] != 'STRUCTURAL_CHECKS_PASSED':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
