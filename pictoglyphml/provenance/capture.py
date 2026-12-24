"""Local run evidence. Readers can check consistency without loading a model."""

import hashlib
import os
import platform
import re
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .files import digest, encode, linked, read, sha256


_STATUSES = {'COMPLETED', 'PAUSED', 'INTERRUPTED', 'FAILED'}
EXTERNAL_REPORTS = ('summary', 'progress', 'status', 'run')
_NAME = re.compile('[a-z][a-z0-9_]{0,95}')
_PART = re.compile('[A-Za-z0-9][A-Za-z0-9_.-]{0,127}')


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds').replace('+00:00', 'Z')


def _environment():
    result = {'python': platform.python_version(), 'system': platform.system(), 'architecture': platform.machine()}
    for name in ('numpy', 'torch'):
        module = sys.modules.get(name)
        if module and hasattr(module, '__version__'):
            result[name] = str(module.__version__)
    return result


def _fingerprints(values):
    if not isinstance(values, dict) or not values:
        raise ValueError('Explicit input and implementation digests are required')
    for key, value in values.items():
        if not isinstance(key, str) or not _NAME.fullmatch(key):
            raise ValueError('Expected a logical evidence name')
        digest(value)


def _fields(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str) or not _NAME.fullmatch(key):
                raise ValueError('Expected a short field name')
            _fields(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _fields(child)
    elif isinstance(value, str):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:+-]{0,119}', value):
            raise ValueError('Use machine-readable tokens or digests, without paths or free text')
    elif value is not None and type(value) not in (float, int, bool):
        raise ValueError('Unsupported evidence field')


def fingerprint(path: Path) -> str:
    if linked(path) or not path.is_file():
        raise ValueError('Expected a regular evidence file')
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _artifacts(root, names):
    hashes = {}
    for name in names:
        if not isinstance(name, str) or name in hashes:
            raise ValueError('Expected distinct relative artifact names')
        path = root
        for part in name.split('/'):
            if not _PART.fullmatch(part) or part.endswith('.') or part.lower() == 'provenance':
                raise ValueError('Invalid artifact name')
            path = path / part
            if linked(path):
                raise ValueError('Linked artifacts are excluded')
        hashes[name] = fingerprint(path)
    return hashes


def _write(path, document):
    raw = encode(document)
    if len(raw) > 8 << 20:
        raise ValueError('Capture exceeds audit size limit')
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(raw)


class _Outcome:
    def __init__(self):
        self.value = None

    def complete(self, *, results, files, status='COMPLETED'):
        if self.value is not None or status not in _STATUSES or not isinstance(results, dict):
            raise ValueError('An attempt must have one valid outcome')
        _fields(results)
        self.value = status, results, list(files)


@contextmanager
def capture(directory, *, experiment, seeds, inputs, parameters, selection, implementation, bound_files=()):
    """Persist the plan before yielding. Publish success only on clean context exit."""
    directory = Path(directory)
    if linked(directory) or not directory.is_dir() or not _NAME.fullmatch(experiment):
        raise ValueError('Expected a local run directory and experiment name')
    if any(linked(part) for part in directory.absolute().parents):
        raise ValueError('Linked run directories are excluded')
    seeds = list(seeds)
    if any(type(s) is not int or not 0 <= s < 2**63 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Expected distinct non-negative integer seeds')
    _fingerprints(inputs)
    _fingerprints(implementation)
    if not isinstance(parameters, dict) or not isinstance(selection, dict) or not selection.get('kind'):
        raise ValueError('Explicit parameters and selection mode are required')
    _fields(parameters)
    _fields(selection)
    bound = _artifacts(directory, bound_files)
    environment = _environment()
    run_id = uuid.uuid4().hex
    start = dict(schema=1, run_id=run_id, experiment=experiment, seeds=seeds, inputs=inputs,
                 parameters=parameters, selection=selection, implementation=implementation, bound_files=bound,
                 environment=environment, environment_sha256=sha256(encode(environment)), started_at=_utc())
    encode(start)
    folder = directory / 'provenance'
    folder.mkdir(mode=0o700)
    with (folder / '.gitignore').open('xb') as stream:
        stream.write(b'*\n')
    start_sha = _write(folder / 'start.json', start)
    clock = time.monotonic_ns()
    outcome = _Outcome()

    def finish(status, results, artifacts):
        body = dict(schema=1, run_id=run_id, start_sha256=start_sha, finished_at=_utc(), status=status,
                    wall_time_ms=(time.monotonic_ns() - clock) // 1_000_000, results=results, artifacts=artifacts)
        _write(folder / 'finish.json', {**body, 'content_sha256': sha256(encode(body))})

    try:
        yield outcome
        if outcome.value is None:
            raise ValueError('Run ended without a recorded outcome')
        status, results, names = outcome.value
        if fingerprint(folder / 'start.json') != start_sha or _artifacts(directory, bound) != bound:
            raise ValueError('Run plan or frozen inputs changed during execution')
        artifacts = _artifacts(directory, names)
        if status == 'COMPLETED' and not artifacts:
            if experiment != 'external':
                raise ValueError('Completed runs require result evidence')
            digest(results.get('summary_sha256'))
        encode(results)
    except BaseException as error:
        try:
            finish('INTERRUPTED' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'FAILED', {}, {})
        except (OSError, ValueError) as write_error:
            error.add_note(f'Cannot save failure evidence ({type(write_error).__name__})')
        raise
    else:
        finish(status, results, artifacts)


def verify_capture(directory, output=None):
    """Check both receipts and their recorded files. Return the verified start and finish documents."""
    directory = Path(directory)
    folder = directory / 'provenance'
    if linked(directory) or linked(folder):
        raise ValueError('Linked evidence directories are excluded')
    start, start_sha = read(folder / 'start.json')
    if not (folder / 'finish.json').is_file():
        raise ValueError('Incomplete capture. No final outcome was recorded')
    finish, _ = read(folder / 'finish.json')
    try:
        if (start['schema'] != 1 or finish['schema'] != 1 or start['run_id'] != finish['run_id']
                or finish['status'] not in _STATUSES or finish['start_sha256'] != start_sha
                or finish['content_sha256'] != sha256(encode({k: v for k, v in finish.items() if k != 'content_sha256'}))
                or start['environment_sha256'] != sha256(encode(start['environment']))):
            raise ValueError('Run identity or evidence digest mismatch')
        _fingerprints(start['inputs'])
        _fingerprints(start['implementation'])
        if (not _NAME.fullmatch(start['experiment']) or not isinstance(start['selection']['kind'], str)
                or not isinstance(start['seeds'], list) or not isinstance(finish['results'], dict)
                or type(finish['wall_time_ms']) is not int or finish['wall_time_ms'] < 0):
            raise ValueError('Malformed capture')
        for files in (start['bound_files'], finish['artifacts']):
            if not isinstance(files, dict) or _artifacts(directory, files) != files:
                raise ValueError('A recorded file has changed')
        if start['experiment'] == 'external':
            results = finish['results']
            expected = {name + '.json': results[name + '_sha256'] for name in EXTERNAL_REPORTS if name + '_sha256' in results}
            if finish['status'] == 'COMPLETED' and 'summary.json' not in expected:
                raise ValueError('Missing external summary')
            if expected and (output is None or linked(Path(output)) or _artifacts(Path(output), expected) != expected):
                raise ValueError('Supply the matching external run directory with --output')
        elif finish['status'] == 'COMPLETED' and not finish['artifacts']:
            raise ValueError('Missing output evidence')
    except (TypeError, KeyError, AttributeError):
        raise ValueError('Malformed capture') from None
    return start, finish
