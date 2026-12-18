from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from .versioning import add_edge, add_node, counts, digest, verify_database

TABLES = {'node': ('id', 'kind', 'properties'), 'edge': ('id', 'source', 'relation', 'target', 'properties')}
MODES = {'next': {'unigram', 'bigram', 'trigram'}, 'restore': {'unigram', 'bigram', 'trigram', 'bidirectional'}}


def readonly(path):
    return path.resolve(strict=True).as_uri() + '?mode=ro'


def merge(db, incoming):
    db.execute('ATTACH DATABASE ? AS incoming', (readonly(incoming),))
    report = {}
    try:
        with db:
            for table, columns in TABLES.items():
                if db.execute(f'PRAGMA main.table_info({table})').fetchall() != db.execute(f'PRAGMA incoming.table_info({table})').fetchall():
                    raise ValueError(f'Schema mismatch: {table}')
                comparison = ' OR '.join(f'a.{c} IS NOT b.{c}' for c in columns[1:])
                conflict = db.execute(f'SELECT a.id FROM main.{table} a JOIN incoming.{table} b ON a.id=b.id WHERE {comparison} LIMIT 1').fetchone()
                if conflict:
                    raise ValueError(f'Conflicting {table} ID: {conflict[0]}')
                existing = db.execute(f'SELECT COUNT(*) FROM main.{table}').fetchone()[0]
                total = db.execute(f'SELECT COUNT(*) FROM incoming.{table}').fetchone()[0]
                shared = db.execute(f'SELECT COUNT(*) FROM main.{table} a JOIN incoming.{table} b ON a.id=b.id').fetchone()[0]
                names = ','.join(columns)
                values = ','.join(f'b.{c}' for c in columns)
                db.execute(f'INSERT INTO main.{table} ({names}) SELECT {values} FROM incoming.{table} b WHERE NOT EXISTS (SELECT 1 FROM main.{table} a WHERE a.id=b.id)')
                actual = db.execute(f'SELECT COUNT(*) FROM main.{table}').fetchone()[0]
                if actual != existing + total - shared:
                    raise ValueError('Union count mismatch')
                report[table] = {'base': existing, 'incoming': total, 'shared': shared, 'union': actual}
            verify_database(db)
    finally:
        db.execute('DETACH DATABASE incoming')
    return report


def add_statistics(db, release, approval, summaries):
    from pictoglyphml.training.sequence.pilot import load_release
    rows = load_release(release, approval)
    hashes = {'release_sha256': digest(release), 'approval_sha256': digest(approval)}
    records = {}
    for path in summaries:
        data = json.loads(path.read_text())
        task = data['task']
        if task not in MODES or task in records or data.get('partition') != 'validation' or data.get('test_evaluated') is not False or any(data.get(k) != v for k, v in hashes.items()) or set(data['results']) != MODES[task]:
            raise ValueError(f'Unexpected statistical evidence: {path}')
        expected = sum(len(r['signs']) - (2 if task == 'restore' else 1) for r in rows if r['partition'] == 'validation')
        for metrics in data['results'].values():
            if metrics['targets'] != expected or not 0 <= metrics['supported'] <= expected or any(not 0 <= metrics[k] <= 1 for k in ('top1_all', 'top5_all', 'top10_all', 'mrr_all', 'coverage')):
                raise ValueError('Invalid statistical metrics')
        records[task] = (path, data)
    if set(records) != set(MODES):
        raise ValueError('Both statistical tasks required')
    corpus = add_node(db, 'SequenceReleaseReference', (hashes['release_sha256'],), {**hashes, 'representation': 'normalised editorial Latin transcription', 'source': 'https://doi.org/10.5281/zenodo.7577788', 'partition_counts': {p: sum(r['partition'] == p for r in rows) for p in ('train','validation','test')}, 'training_eligible': False, 'test_evaluated': False})
    for task, (path, data) in records.items():
        run = add_node(db, 'SequenceStatisticalRun', (digest(path),), {'task': task, 'summary_sha256': digest(path), 'source_path': str(path), **hashes, 'partition': 'validation', 'training_eligible': False, 'test_evaluated': False})
        add_edge(db, run, 'EVALUATES_SEQUENCE_RELEASE', corpus, {'training_eligible': False})
        for mode, metrics in data['results'].items():
            measurement = add_node(db, 'SequenceStatisticalMeasurement', (run, mode), {'mode': mode, 'metrics': metrics, 'training_eligible': False, 'partition': 'validation'})
            add_edge(db, run, 'HAS_SEQUENCE_MEASUREMENT', measurement, {'training_eligible': False})
    return 7


def consolidate(base, incoming, release, approval, summaries, output):
    parents = [base.resolve(strict=True), incoming.resolve(strict=True)]
    inputs = [*parents, release, approval, *summaries]
    output = output.resolve()
    if output.exists() or any(output.is_relative_to(p.parent.resolve()) for p in inputs):
        raise ValueError('Choose a fresh output outside source directories')
    for p in parents:
        wal = Path(str(p) + '-wal')
        if wal.exists() and wal.stat().st_size:
            raise ValueError(f'Active or uncheckpointed WAL: {p}')
    before = {str(p): digest(p) for p in inputs}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.kg-consolidation-', dir=output.parent) as temp:
        stage = Path(temp)/'graph'
        stage.mkdir()
        target = stage/'knowledge-graph.sqlite3'
        with closing(sqlite3.connect(readonly(parents[0]), uri=True)) as src, closing(sqlite3.connect(target)) as db:
            src.backup(db)
            db.execute('PRAGMA journal_mode=DELETE')
        with closing(sqlite3.connect(target, uri=True)) as db:
            db.execute('PRAGMA foreign_keys=ON')
            union = merge(db, parents[1])
            with db:
                measurements = add_statistics(db, release, approval, summaries)
                verify_database(db)
            totals = counts(db)
        if any(digest(p) != before[str(p)] for p in inputs):
            raise ValueError('Source evidence changed')
        for p in parents:
            wal = Path(str(p)+'-wal')
            if wal.exists() and wal.stat().st_size:
                raise ValueError('Source WAL appeared during consolidation')
        evidence = stage/'evidence'
        evidence.mkdir()
        for p in summaries:
            task = json.loads(p.read_text())['task']
            dest = evidence/f'{task}-summary.json'
            shutil.copyfile(p, dest)
            if digest(dest) != before[str(p)]:
                raise ValueError('Evidence copy mismatch')
        report = {'input_sha256': before, 'union': union, 'final': totals, 'statistical_measurements': measurements, 'graph_sha256': digest(target), 'implementation_sha256': digest(Path(__file__)), 'training_eligible': False, 'test_evaluated': False, 'limitations': ['Exact ID union only; no semantic entity resolution.', 'LIRE aggregate validation measurements only; no test text or new historical assertions imported.']}
        (stage/'summary.json').write_text(json.dumps(report, indent=2))
        if output.exists():
            raise FileExistsError(output)
        os.rename(stage, output)
    return report


def main():
    p = argparse.ArgumentParser(description='Consolidate immutable graph parents and LIRE statistical evidence')
    for name in ('base','incoming','release','approval','output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--summaries', nargs=2, type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(consolidate(a.base,a.incoming,a.release,a.approval,a.summaries,a.output), indent=2))


if __name__ == '__main__':
    main()
