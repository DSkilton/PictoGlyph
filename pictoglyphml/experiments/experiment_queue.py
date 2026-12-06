"""Store and submit local research experiments in a persistent queue."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_STATE = Path.home() / '.local/state/pictoglyph/experiment-queue'
REPOSITORY = Path(__file__).resolve().parents[2]
MODULE_PREFIX = 'pictoglyphml.experiments.'
EXPERIMENTS = Path('/mnt/e/ml/experiments/pictoglyph')
REGISTRY = {
    'smoke': (None, (), ()),
    'visualise-results': ('experiment_visualisation', ('experiment_visualisation', 'visualisation_charts'), ('source',)),
    'feature-analysis': ('feature_analysis', ('feature_analysis', 'dataset_profiler', 'dataset_balance_analysis', 'dataset_partitioning', 'curriculum_difficulty_analysis', 'experiment_reporting'), ('spatial', 'partitions')),
    'dataset-balance': ('dataset_balance_analysis', ('dataset_balance_analysis', 'dataset_partitioning', 'curriculum_difficulty_analysis', 'experiment_reporting'), ('pilot', 'spatial', 'partitions')),
    'dataset-profile': ('dataset_profiler', ('dataset_profiler', 'curriculum_difficulty_analysis', 'experiment_reporting'), ('input',)),
    'curriculum-difficulty': ('curriculum_difficulty_analysis', ('curriculum_difficulty_analysis', 'experiment_reporting'), ('input',)),
    'dataset-partitioning': ('dataset_partitioning', ('dataset_partitioning', 'curriculum_difficulty_analysis', 'experiment_reporting'), ('spatial', 'curriculum')),
}
DEFAULT_INPUTS = {'source': None, 'pilot': EXPERIMENTS / 'e05-meh-v1.1', 'partitions': EXPERIMENTS / 'e06a-dataset-partitioning-v1', 'input': EXPERIMENTS / 'e05b-spatial-complexity-v1', 'spatial': EXPERIMENTS / 'e05b-spatial-complexity-v1', 'curriculum': EXPERIMENTS / 'e05c-curriculum-difficulty-v1'}
TERMINAL = {'SUCCEEDED', 'FAILED', 'INTERRUPTED', 'CANCELLED'}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git_revision(repository):
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repository, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def code_hashes(repository, kind):
    _, modules, _ = REGISTRY[kind]
    if kind not in ('smoke', 'visualise-results'):
        modules = (*modules, 'experiment_visualisation', 'visualisation_charts')
    return {f'{module}.py': sha256(repository / 'pictoglyphml/experiments' / f'{module}.py') for module in ('experiment_queue', 'experiment_worker', *modules)}


def input_hashes(inputs):
    return {name: sha256(Path(path) / 'summary.json') for name, path in inputs.items()}


def build_command(job):
    kind = job['kind']
    module, _, names = REGISTRY[kind]
    spec = job['spec']
    if set(spec['inputs']) != set(names):
        raise ValueError('Unexpected registered input arguments')
    prefix = [spec['python'], '-B', '-u']
    if kind == 'smoke':
        return prefix + ['-c', 'print("PictoGlyph experiment queue smoke test passed", flush=True)']
    args = [argument for name in names for argument in (f'--{name}', spec['inputs'][name])]
    return prefix + ['-m', MODULE_PREFIX + module, *args, '--output', str(Path(job['directory']) / 'results')]


class ExperimentQueue:
    def __init__(self, state=DEFAULT_STATE):
        self.state = Path(state).expanduser().resolve()
        self.state.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.database = self.state / 'queue.sqlite3'
        with self.connection() as conn:
            conn.execute('CREATE TABLE IF NOT EXISTS jobs (sequence INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, status TEXT NOT NULL, spec TEXT NOT NULL, directory TEXT NOT NULL, submitted_at TEXT NOT NULL, started_at TEXT, finished_at TEXT, exit_code INTEGER, error TEXT)')
            conn.execute('CREATE INDEX IF NOT EXISTS jobs_status_sequence ON jobs(status, sequence)')

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.database, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def decode(row):
        if row is None:
            return None
        job = dict(row)
        job['spec'] = json.loads(job['spec'])
        return job

    def submit(self, kind, inputs=None):
        if kind not in REGISTRY:
            raise ValueError(f'Unknown experiment: {kind}')
        _, _, names = REGISTRY[kind]
        supplied = inputs or {}
        if set(supplied) - set(names):
            raise ValueError('Unexpected inputs for experiment')
        if any(supplied.get(name, DEFAULT_INPUTS[name]) is None for name in names):
            raise ValueError('Explicit --source is required')
        resolved = {name: str(Path(supplied.get(name, DEFAULT_INPUTS[name])).expanduser().resolve(strict=True)) for name in names}
        identifier = uuid.uuid4().hex
        directory = self.state / 'jobs' / identifier
        if any(directory.is_relative_to(Path(path)) for path in resolved.values()):
            raise ValueError('Job output must be outside input directories')
        spec = {'version': 1, 'repository': str(REPOSITORY), 'python': sys.executable, 'git_revision': git_revision(REPOSITORY), 'code_hashes': code_hashes(REPOSITORY, kind), 'inputs': resolved, 'input_summary_hashes': input_hashes(resolved), 'resource': 'CPU'}
        with self.connection() as conn:
            conn.execute('INSERT INTO jobs(id, kind, status, spec, directory, submitted_at) VALUES (?, ?, ?, ?, ?, ?)', (identifier, kind, 'QUEUED', json.dumps(spec, sort_keys=True), str(directory), now()))
        return self.get(identifier)

    def get(self, identifier):
        with self.connection() as conn:
            row = conn.execute('SELECT * FROM jobs WHERE id = ?', (identifier,)).fetchone()
        if row is None:
            raise ValueError(f'Unknown job: {identifier}')
        return self.decode(row)

    def list(self):
        with self.connection() as conn:
            return [self.decode(row) for row in conn.execute('SELECT * FROM jobs ORDER BY sequence')]

    def claim(self):
        with self.connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute("SELECT * FROM jobs WHERE status = 'QUEUED' ORDER BY sequence LIMIT 1").fetchone()
            if row is None:
                return None
            conn.execute("UPDATE jobs SET status = 'RUNNING', started_at = ? WHERE id = ?", (now(), row['id']))
            return self.decode(conn.execute('SELECT * FROM jobs WHERE id = ?', (row['id'],)).fetchone())

    def finish(self, identifier, status, exit_code=None, error=None):
        if status not in TERMINAL - {'CANCELLED'}:
            raise ValueError('Invalid final status')
        with self.connection() as conn:
            result = conn.execute("UPDATE jobs SET status = ?, finished_at = ?, exit_code = ?, error = ? WHERE id = ? AND status = 'RUNNING'", (status, now(), exit_code, error, identifier))
            if result.rowcount != 1:
                raise ValueError('Job is not running')

    def recover_interrupted(self):
        with self.connection() as conn:
            return conn.execute("UPDATE jobs SET status = 'INTERRUPTED', finished_at = ?, error = ? WHERE status = 'RUNNING'", (now(), 'Previous worker stopped without recording completion; inspect logs before resubmitting.')).rowcount

    def cancel(self, identifier):
        with self.connection() as conn:
            result = conn.execute("UPDATE jobs SET status = 'CANCELLED', finished_at = ? WHERE id = ? AND status = 'QUEUED'", (now(), identifier))
            if result.rowcount != 1:
                raise ValueError('Only queued jobs can be cancelled')


def main():
    parser = argparse.ArgumentParser(description='Persistent local PictoGlyph experiment queue')
    parser.add_argument('--state', type=Path, default=DEFAULT_STATE)
    commands = parser.add_subparsers(dest='command', required=True)
    submit = commands.add_parser('submit')
    submit.add_argument('kind', choices=REGISTRY)
    for name in DEFAULT_INPUTS:
        submit.add_argument(f'--{name}', type=Path)
    commands.add_parser('list')
    for command in ('show', 'cancel'):
        commands.add_parser(command).add_argument('id')
    args = parser.parse_args()
    try:
        queue = ExperimentQueue(args.state)
        if args.command == 'submit':
            result = queue.submit(args.kind, {name: getattr(args, name) for name in DEFAULT_INPUTS if getattr(args, name) is not None})
        elif args.command == 'show':
            result = queue.get(args.id)
        elif args.command == 'cancel':
            queue.cancel(args.id)
            result = queue.get(args.id)
        else:
            result = [{key: job[key] for key in ('id', 'kind', 'status', 'submitted_at', 'started_at', 'finished_at', 'exit_code', 'directory', 'error')} for job in queue.list()]
        print(json.dumps(result, indent=2), flush=True)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
