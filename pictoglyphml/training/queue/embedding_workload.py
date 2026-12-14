from __future__ import annotations

import argparse
import csv
import fcntl
import gzip
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from .integrity import digest, now
from .models import JobStatus

EMBEDDING = 'embedding'
PRIORITY = 1000


def reserved_hashes(directory):
    report = json.loads((directory / 'summary.json').read_text())
    path = directory / 'reserved-hashes.csv.gz'
    if report['status'] != 'RESERVED_HASH_AUDIT_COMPLETE' or report['counts']['unresolved'] != 0 or digest(path) != report['reserved_hashes_sha256']:
        raise ValueError('Complete, checksum-verified reserved audit required')
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    import re
    if len(rows) != report['counts']['reserved_occurrences'] or any(row['status'] != 'HASHED' or not re.fullmatch('[0-9a-f]{64}', row['sha256']) for row in rows):
        raise ValueError('Invalid reserved hash rows')
    hashes = {row['sha256'] for row in rows}
    if len(hashes) != report['distinct_reserved_hashes']:
        raise ValueError('Reserved hash count mismatch')
    return hashes


class EmbeddingWorkload:
    def __init__(self, configuration):
        self.configuration = configuration

    def snapshot(self):
        repo = self.configuration.repository
        base = repo / 'pictoglyphml/experiments'
        files = [*[base / f'{name}.py' for name in ('pg_mvp_pipeline', 'pg_multiscript_explorer', 'pg_multiscript_archives', 'pg_image_augmentation', 'pg_ingestion_constants')], *sorted((repo / 'pictoglyphml/training/queue').glob('*.py'))]
        return {str(path.relative_to(repo)): digest(path) for path in files}

    def approval(self, job, data_root, inventory, recovered, reviewer, noncommercial):
        if job.trainer != EMBEDDING or job.status != JobStatus.PLANNED or not reviewer.strip():
            raise ValueError('Planned embedding job and reviewer required')
        data_root, inventory, recovered = (Path(path).resolve(strict=True) for path in (data_root, inventory, recovered))
        if not all(path.is_relative_to(self.configuration.root.parent) for path in (data_root, inventory, recovered)) or not inventory.is_relative_to(self.configuration.root / 'experiments'):
            raise ValueError('Evidence must reside in configured PictoGlyph storage')
        if not data_root.is_dir():
            raise ValueError('Data root must be a directory')
        minutes, batch_size = job.parameters['minutes'], job.parameters['batch_size']
        if type(minutes) is not int or not 5 <= minutes <= 30 or type(batch_size) is not int or not 1 <= batch_size <= 32:
            raise ValueError('Use 5–30 minutes and batch size 1–32')
        hashes = reserved_hashes(recovered)
        report = json.loads((recovered / 'summary.json').read_text())
        matches = [Path(p) for p in report['input_sha256'] if Path(p).parent.name.startswith('cohort-audit-') and Path(p).name == 'summary.json']
        if len(matches) != 1 or digest(matches[0]) != report['input_sha256'][str(matches[0])]:
            raise ValueError('Original cohort audit evidence missing or changed')
        audit = json.loads(matches[0].read_text())
        if Path(audit['inventory']).resolve() != inventory or [inventory.stat().st_size, inventory.stat().st_mtime_ns] != audit['inventory_stat']:
            raise ValueError('Inventory differs from reserved audit')
        return {'version': 1, 'kind': 'LOCAL_EXPLORATORY_INFERENCE', 'training_approved': False, 'reviewer': reviewer, 'noncommercial': bool(noncommercial), 'data_root': str(data_root), 'inventory': str(inventory), 'inventory_stat': audit['inventory_stat'], 'recovered': str(recovered), 'recovered_sha256': digest(recovered / 'summary.json'), 'reserved_sha256': digest(recovered / 'reserved-hashes.csv.gz'), 'reserved_count': len(hashes), 'source_sha256': self.snapshot(), 'repository': str(self.configuration.repository), 'python': str(Path(sys.executable).resolve()), 'approved_at': now()}

    def verify(self, job):
        a = job.approval or {}
        if a.get('kind') != 'LOCAL_EXPLORATORY_INFERENCE' or a.get('training_approved') is not False or a.get('source_sha256') != self.snapshot() or a.get('repository') != str(self.configuration.repository) or a.get('python') != str(Path(sys.executable).resolve()):
            raise ValueError('Embedding approval or source changed; review again')
        inventory, recovered = Path(a['inventory']), Path(a['recovered'])
        if [inventory.stat().st_size, inventory.stat().st_mtime_ns] != a['inventory_stat'] or digest(recovered / 'summary.json') != a['recovered_sha256'] or digest(recovered / 'reserved-hashes.csv.gz') != a['reserved_sha256']:
            raise ValueError('Embedding evidence changed')

    def command(self, job):
        output = self.configuration.root / 'experiments' / ('background-' + job.id)
        command = [sys.executable, '-B', '-u', '-m', 'pictoglyphml.training.queue.embedding_workload', '--research', str(self.configuration.root), '--job', job.id]
        return command, output


def require_inherited_lock(path):
    fd = int(os.environ.get('PICTOGLYPH_EMBEDDING_LOCK_FD', '-1'))
    if fd < 0 or not os.path.samestat(os.fstat(fd), path.stat()):
        raise ValueError('This workload requires the queue GPU lock')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def run(configuration, job):
    from . import archive_sources as legacy
    from pictoglyphml.experiments import pg_mvp_pipeline as pipeline, pg_multiscript_explorer as explorer, pg_multiscript_archives as archives, pg_image_augmentation as augmentation
    deadline = time.monotonic() + job.parameters['minutes'] * 60
    require_inherited_lock(configuration.root / 'experiments/eligible-embeddings.lock')
    a = job.approval
    root, inventory, recovered = (Path(a[k]) for k in ('data_root', 'inventory', 'recovered'))
    experiments = configuration.root / 'experiments'
    output = experiments / ('background-' + job.id)
    cache = experiments / 'mmm-siglip2-v1'
    forbidden, fingerprints = archives.base.excluded_hashes(cache, [experiments / 'met-screening-20261210-153315', experiments / 'met-screening-validation-20261211-165027'])
    forbidden = set(forbidden) | reserved_hashes(recovered)
    old, _, _ = pipeline.known_hashes(experiments, cache, exclude=output)
    seen = set(old) | legacy.known_queue_hashes(experiments, output)
    candidates, _ = legacy.read_audit(inventory)
    candidates = {path: [row for row in rows if row[1] not in seen and row[1] not in forbidden] for path, rows in candidates.items()}
    candidates = {path: rows for path, rows in candidates.items() if rows}
    approved = legacy.verify_sources(root, candidates, a['reviewer'], a['noncommercial']) if candidates and time.monotonic() < deadline else []
    EmbeddingWorkload(configuration).verify(job)
    output.mkdir(parents=True, exist_ok=False)
    def summary(status, **extra):
        result = {'status': status, 'training_approved': False, **extra}
        legacy.atomic_json(output / 'summary.json', result)
        print(json.dumps(result, indent=2), flush=True)
        return result
    if time.monotonic() >= deadline:
        return summary('SLICE_EXPIRED_BEFORE_INFERENCE', records=0)
    if not approved:
        return summary('NO_ELIGIBLE_IMAGES', records=0)
    import numpy as np
    import torch
    import transformers
    import shutil
    from PIL import Image
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback')
    encoder = augmentation.FrozenImageEncoder({'model': explorer.MODEL, 'revision': explorer.REVISION}, 'cuda')
    profile = {'model': explorer.MODEL, 'revision': explorer.REVISION, 'device': str(encoder.device), 'hardware': torch.cuda.get_device_name(encoder.device), 'dtype': str(next(encoder.model.parameters()).dtype), 'torch': str(torch.__version__), 'transformers': transformers.__version__, 'numpy': np.__version__, 'pillow': Image.__version__, 'encoder_sha256': digest(augmentation.__file__)}
    registry = output / 'registry.json'
    legacy.atomic_json(registry, {'entries': [entry for entry, _, _, _ in approved], 'notes': ['Local exploratory inference only; no training approval.']})
    protocol = {'root': str(root), 'profile': profile, 'registry_sha256': digest(registry), 'fingerprints': fingerprints, 'implementation_sha256': digest(__file__), 'source_sha256': a['source_sha256'], 'reserved_hashes_sha256': a['reserved_sha256'], 'audit_path': str(inventory), 'audit_stat': a['inventory_stat'], 'selection': 'P1 bounded audited ZIP inference; no training approval'}
    counts, issues, groups = Counter(), Counter(), {}
    for entry, path, stamp, rows in approved:
        groups.setdefault(entry['era'], []).append(legacy.archive_batches(entry, path, stamp, rows, seen, forbidden, job.parameters['batch_size'], deadline, issues, archives.decode))
    stream = legacy.interleave(groups)
    with closing(sqlite3.connect(output / 'queue.sqlite3')) as db:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE config(id INTEGER PRIMARY KEY, value TEXT NOT NULL)')
        db.execute('CREATE TABLE records(sha TEXT PRIMARY KEY, metadata TEXT NOT NULL, vector BLOB NOT NULL)')
        db.execute('INSERT INTO config VALUES(1,?)', (legacy.canonical(protocol),))
        db.commit()
        try:
            for batch in stream:
                if time.monotonic() >= deadline:
                    break
                if shutil.disk_usage(output).free < 10 * legacy.GIB:
                    raise RuntimeError('Insufficient research storage')
                with open('/proc/meminfo') as memory:
                    if int(next(line.split()[1] for line in memory if line.startswith('MemAvailable:'))) * 1024 < 3 * legacy.GIB:
                        raise RuntimeError('Insufficient available memory')
                batch = [row for row in batch if row[0] not in seen]
                if not batch:
                    continue
                vectors = np.asarray(encoder([row[2] for row in batch]), dtype=np.float32)
                if vectors.shape != (len(batch), 768) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
                    raise ValueError('Invalid encoder output')
                db.executemany('INSERT INTO records VALUES(?,?,?)', [(sha, legacy.canonical(meta), vector.astype('<f4').tobytes()) for (sha, meta, _), vector in zip(batch, vectors)])
                db.commit()
                seen.update(row[0] for row in batch)
                counts.update(row[1]['collection'] for row in batch)
                if sum(counts.values()) // 1000 != (sum(counts.values()) - len(batch)) // 1000:
                    print(f'P1 committed {sum(counts.values()):,} vectors', flush=True)
        finally:
            stream.close()
            for generators in groups.values():
                for generator in generators:
                    generator.close()
        total = db.execute('SELECT COUNT(*) FROM records').fetchone()[0]
    return summary('EXPLORATORY_ARCHIVE_IMAGE_EMBEDDINGS', records=total, new_this_invocation=total, protocol=protocol, collections_this_invocation=dict(counts), issue_counts=dict(issues), time_limit_reached=time.monotonic() >= deadline)


def main():
    from .configuration import QueueConfiguration
    from .repository import SQLiteJobRepository
    parser = argparse.ArgumentParser()
    parser.add_argument('--research', required=True, type=Path)
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    config = QueueConfiguration(args.research, QueueConfiguration.defaults().repository)
    job = SQLiteJobRepository(config).get(args.job)
    if job.status != JobStatus.RUNNING or job.trainer != EMBEDDING:
        raise ValueError('Only a claimed embedding job can execute')
    EmbeddingWorkload(config).verify(job)
    run(config, job)


if __name__ == '__main__':
    main()
