from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        with temp.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def slug(value):
    return re.sub(r'[^a-zA-Z0-9_-]+', '-', str(value)).strip('-_').lower()[:80] or 'run'


def set_all_seeds(seed):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def environment():
    def git(*args):
        try:
            return subprocess.check_output(['git', *args], text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
        except (OSError, subprocess.SubprocessError):
            return None
    packages = {}
    for name in ('torch', 'transformers', 'numpy', 'pillow', 'tensorboard', 'psutil', 'scikit-learn', 'umap-learn', 'plotly', 'matplotlib'):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    status = git('status', '--porcelain')
    return {'python': sys.version, 'platform': platform.platform(), 'packages': packages, 'git_commit': git('rev-parse', 'HEAD'), 'git_dirty': bool(status) if status is not None else None, 'git_status': status, 'pid': os.getpid()}


class Experiment:
    def __init__(self, root, tag, config, callbacks=(), inputs=None, source_files=(), parent_run=None):
        self.config = json.loads(json.dumps(config, allow_nan=False))
        self.env = environment()
        self.inputs = {name: {'path': str(Path(path)), 'sha256': file_sha256(path)} for name, path in (inputs or {}).items()}
        self.code = {str(Path(p)): file_sha256(p) for p in source_files}
        self.fingerprint = canonical_hash({'config': self.config, 'inputs': {k: v['sha256'] for k, v in self.inputs.items()}, 'code': self.code, 'git_commit': self.env['git_commit'], 'packages': self.env['packages']})
        self.run_id = f'{datetime.now(timezone.utc):%Y-%m-%dT%H%M%S%fZ}_{slug(tag)}_{self.fingerprint[:12]}_{uuid.uuid4().hex[:8]}'
        self.directory = Path(root) / self.run_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.callbacks = tuple(callbacks)
        self.parent_run = parent_run
        self.started = utc_now()
        self.clock = time.monotonic()
        self.sequence = 0
        self.artifacts = {}
        self.results = []
        self.logger = logging.getLogger(f'pictoglyph.run.{self.run_id}')
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.handler = logging.FileHandler(self.directory / 'application.log', encoding='utf-8')
        self.handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        self.logger.addHandler(self.handler)
        atomic_json(self.directory / 'configuration.json', {'run_id': self.run_id, 'fingerprint': self.fingerprint, 'configuration': self.config, 'inputs': self.inputs, 'implementation': self.code, 'parent_run': parent_run})
        atomic_json(self.directory / 'environment.json', self.env)
        self._status('RUNNING')

    def _status(self, state, error=None):
        atomic_json(self.directory / 'run.json', {'run_id': self.run_id, 'fingerprint': self.fingerprint, 'state': state, 'started_at': self.started, 'updated_at': utc_now(), 'elapsed_seconds': time.monotonic() - self.clock, 'parent_run': self.parent_run, 'error': error, 'artifacts': self.artifacts, 'results': self.results})

    def event(self, kind, **data):
        self.sequence += 1
        record = {'sequence': self.sequence, 'timestamp': utc_now(), 'elapsed_seconds': time.monotonic() - self.clock, 'activity': self.run_id, 'event': kind, **data}
        with (self.directory / 'provenance.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        self.logger.info('%s %s', kind, json.dumps(data, ensure_ascii=False, allow_nan=False))
        for callback in self.callbacks:
            callback.on_event(self, record)

    def record_artifact(self, path, role):
        path = Path(path)
        self.artifacts[role] = {'path': str(path), 'sha256': file_sha256(path), 'bytes': path.stat().st_size}
        self.event('artifact_generated', role=role, entity=self.artifacts[role])

    def record_result(self, partition, method, metrics, cohort):
        row = {'partition': partition, 'method': method, 'metrics': metrics, 'cohort': cohort}
        self.results.append(row)
        self.event('evaluation_result', **row)

    def __enter__(self):
        try:
            self.event('run_started', used=self.inputs, parent_run=self.parent_run)
        except BaseException as exc:
            self.__exit__(type(exc), exc, exc.__traceback__)
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        state = 'COMPLETED' if exc is None else 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED'
        error = None if exc is None else f'{exc_type.__name__}: {exc}'
        close_errors = []
        try:
            self.event('run_finished', state=state, error=error)
        except Exception as failure:
            close_errors.append(str(failure))
        for callback in reversed(self.callbacks):
            try:
                callback.close()
            except Exception as failure:
                close_errors.append(str(failure))
        if close_errors:
            state = 'FAILED'
            error = '; '.join(([error] if error else []) + close_errors)
        try:
            self._status(state, error)
        finally:
            self.logger.removeHandler(self.handler)
            self.handler.close()
        if exc is None and close_errors:
            raise RuntimeError(error)
        return False


def list_runs(root):
    for path in sorted(Path(root).glob('*/run.json')):
        yield json.loads(path.read_text(encoding='utf-8'))


def completed_runs(root):
    return (row for row in list_runs(root) if row['state'] == 'COMPLETED')


def rank_runs(root, metric, cohort):
    rows = []
    for run in completed_runs(root):
        for result in run['results']:
            score = result['metrics'].get(metric)
            if result['partition'] == 'validation' and result['cohort'] == cohort and isinstance(score, (float, int)):
                rows.append({'run_id': run['run_id'], 'method': result['method'], 'score': score})
    return sorted(rows, key=lambda r: (-r['score'], r['run_id'], r['method']))


@contextmanager
def output_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / '.benchmark.lock'
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f'Benchmark already locked: {lock}; verify no active process before clearing a stale lock') from exc
    try:
        atomic_json(lock / 'owner.json', {'pid': os.getpid(), 'host': platform.node(), 'started_at': utc_now()})
        yield
    finally:
        (lock / 'owner.json').unlink(missing_ok=True)
        lock.rmdir()
