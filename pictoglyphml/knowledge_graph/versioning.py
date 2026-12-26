import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


DATABASE_NAME = 'knowledge-graph.sqlite3'
EVIDENCE_FILES = ('report.json', 'comparison.csv', 'ranks.csv')
REQUIRED_FIELDS = {'job_id', 'fraction', 'mode', 'queries', 'top_1', 'top_5', 'mrr'}
PROBABILITY_FIELDS = ('top_1', 'top_5', 'mrr', 'balanced_top_1', 'macro_document_top_1', 'shortlist_recall')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def identifier(kind, *parts):
    return 'pg-version:' + kind + ':' + hashlib.sha256(canonical(parts).encode()).hexdigest()


def add_node(db, kind, identity, properties):
    node_id = identifier(kind, *identity)
    db.execute('INSERT INTO node(id, kind, properties) VALUES (?, ?, ?)', (node_id, kind, canonical(properties)))
    return node_id


def add_edge(db, source, relation, target, properties):
    edge_id = identifier('edge', source, relation, target)
    db.execute('INSERT INTO edge(id, source, relation, target, properties) VALUES (?, ?, ?, ?, ?)', (edge_id, source, relation, target, canonical(properties)))


def counts(db):
    return {table: db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] for table in ('node', 'edge')}


def read_measurements(path):
    seen = set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED_FIELDS <= set(reader.fieldnames or ()):
            raise ValueError(f'Unexpected comparison schema: {reader.fieldnames}')
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError('Malformed comparison row')
            if not row['job_id'].strip() or not row['mode'].strip():
                raise ValueError('Missing model or retrieval mode')
            fraction = float(row['fraction'])
            queries = int(row['queries'])
            if not 0 <= fraction <= 1 or queries <= 0:
                raise ValueError('Invalid damage fraction or query count')
            key = (row['job_id'], fraction, row['mode'])
            if key in seen:
                raise ValueError(f'Duplicate measurement: {key}')
            seen.add(key)
            metrics = dict(row, fraction=fraction, queries=queries)
            for field in PROBABILITY_FIELDS:
                if field in row:
                    raw = row[field].strip()
                    if raw.lower() in ('', 'none', 'null', 'nan'):
                        if field in ('top_1', 'top_5', 'mrr'):
                            raise ValueError(f'Missing required metric: {field}')
                        metrics[field] = None
                    else:
                        metric = float(raw)
                        if not math.isfinite(metric) or not 0 <= metric <= 1:
                            raise ValueError(f'Invalid metric: {field}')
                        metrics[field] = metric
            yield key, metrics
    if not seen:
        raise ValueError('No measurements')


def verify_database(db):
    if db.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
        raise ValueError('SQLite quick_check failed')
    if db.execute('PRAGMA foreign_key_check').fetchone() is not None:
        raise ValueError('Foreign-key violation detected')


def create_version(source, damage, output):
    source = source.resolve(strict=True)
    damage = damage.resolve(strict=True)
    output = output.resolve()
    if output.exists() or output == source.parent or output.is_relative_to(source.parent) or output.is_relative_to(damage):
        raise ValueError('Output must be a fresh version directory outside existing evidence')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.graph-staging-', dir=output.parent))
    try:
        evidence = stage / 'evidence' / 'damage'
        evidence.mkdir(parents=True)
        hashes = {}
        for name in EVIDENCE_FILES:
            original = damage / name
            before = digest(original)
            shutil.copyfile(original, evidence / name)
            if before != digest(evidence / name) or before != digest(original):
                raise ValueError(f'Evidence changed during copy: {name}')
            hashes[name] = before
        report = json.loads((evidence / 'report.json').read_text(encoding='utf-8'))
        if not isinstance(report, dict):
            raise ValueError('Expected an object in report.json')
        measurements = list(read_measurements(evidence / 'comparison.csv'))
        database = stage / DATABASE_NAME
        with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)) as parent, closing(sqlite3.connect(database)) as db:
            parent.execute('PRAGMA query_only=ON')
            parent.backup(db)
            db.execute('PRAGMA journal_mode=DELETE')
        parent_snapshot_sha = digest(database)
        with closing(sqlite3.connect(database)) as db, db:
            db.execute('PRAGMA foreign_keys=ON')
            verify_database(db)
            before_counts = counts(db)
            run_id = identifier('DamageRetrievalRun', hashes)
            if db.execute('SELECT 1 FROM node WHERE id=?', (run_id,)).fetchone():
                raise ValueError('This evidence run is already imported')
            run_id = add_node(db, 'DamageRetrievalRun', (hashes,), {'evidence_sha256': hashes, 'source_directory': str(damage), 'report': report, 'evidence_type': 'computational_evaluation', 'review_status': 'UNREVIEWED', 'training_eligible': False, 'partition_verified_by_importer': False})
            for key, metrics in measurements:
                measurement = add_node(db, 'DamageRetrievalMeasurement', (run_id, *key), {'metrics': metrics, 'evidence_type': 'aggregate_measurement', 'review_status': 'UNREVIEWED', 'training_eligible': False})
                add_edge(db, run_id, 'HAS_DAMAGE_MEASUREMENT', measurement, {'training_eligible': False})
            verify_database(db)
            after_counts = counts(db)
        manifest = {'schema_version': 1, 'graph_version': output.name, 'created_at': datetime.now(timezone.utc).isoformat(), 'parent_database': str(source), 'parent_snapshot_sha256': parent_snapshot_sha, 'graph_sha256': digest(database), 'implementation_sha256': digest(Path(__file__)), 'source_evidence_sha256': hashes, 'source_evidence_directory': str(damage), 'before': before_counts, 'after': after_counts, 'imported_measurements': len(measurements), 'training_eligible': False, 'notes': ['Parent fingerprint identifies the consistent SQLite backup before import; its bytes may differ from the original database file.', 'Aggregate evidence only; ranks preserved but not interpreted or imported.', 'No change to historical assertions, existing predictions, evaluation partitions or approved training releases.']}
        (stage / 'version.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if output.exists():
            raise FileExistsError(output)
        os.rename(stage, output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description='Create a versioned read-only-parent graph with isolated damage evaluation evidence')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--damage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(create_version(args.source, args.damage, args.output), indent=2))


if __name__ == '__main__':
    main()
