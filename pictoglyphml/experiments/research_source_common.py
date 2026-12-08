"""Verify local research snapshots and stage source-specific evidence without approval."""
import json
import re
from pathlib import Path, PurePosixPath
from pictoglyphml.experiments.inventory_common import digest


def local_file(root, name):
    """Resolve a manifest member without accepting traversal or symbolic links."""
    root = Path(root).resolve(strict=True)
    if not isinstance(name, str) or '\\' in name or '\x00' in name:
        raise ValueError(f'Invalid member: {name!r}')
    relative = PurePosixPath(name)
    if relative.is_absolute() or not relative.parts or '..' in relative.parts or ':' in name:
        raise ValueError(f'Unsafe member: {name!r}')
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f'Symlinked member: {name}')
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError(f'Missing or unsafe member: {name}')
    return path


def verify_members(root, manifest, entries):
    """Verify the recorded SHA-256 of each member and return safe paths."""
    paths = {}; hashes = {}
    for name, expected in entries:
        if name in paths or not isinstance(expected, str) or not re.fullmatch('[a-f0-9]{64}', expected):
            raise ValueError(f'Duplicate member or invalid hash: {name}')
        path = local_file(root, name)
        if digest(path) != expected:
            raise ValueError(f'Changed source member: {name}')
        paths[name] = path
        hashes[name] = expected
    if not paths:
        raise ValueError('Empty source manifest')
    hashes[manifest.name] = digest(manifest)
    return paths, hashes


def acquisition_snapshot(root, repository=None, sigla=False):
    """Verify an acquisition manifest, keeping its source rights assertions unchanged."""
    manifest = local_file(root, 'manifest.json' if sigla else 'acquisition-manifest.json')
    data = json.loads(manifest.read_text(encoding='utf-8'))
    if repository and data.get('repository') != repository:
        raise ValueError('Unexpected source repository')
    if sigla and data.get('source') != 'https://sigla.phis.me/':
        raise ValueError('Unexpected SigLA source')
    if data.get('trainingDataApproved') is not False or data.get('databaseImportApproved') is not False:
        raise ValueError('Expected an unapproved research acquisition')
    key = 'file' if sigla else 'path'
    paths, hashes = verify_members(root, manifest, ((r[key], r['sha256']) for r in data['files']))
    return data, paths, hashes


def completed_report(root, names):
    """Read a completed report and verify the files required by a downstream adapter."""
    manifest = local_file(root, 'summary.json')
    data = json.loads(manifest.read_text(encoding='utf-8'))
    if data.get('trainingDataApproved') is not False or data.get('databaseImportApproved') is not False:
        raise ValueError('Expected an unapproved research report')
    paths, hashes = verify_members(root, manifest, ((n, data['output_hashes'][n]) for n in names))
    return data, paths, hashes


def read_jsonl(path, limit=200000):
    """Read a bounded JSONL table without evaluating source code."""
    rows = []
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            if len(rows) >= limit or len(line) > 16 * 1024 * 1024:
                raise ValueError('JSONL exceeds adapter limits')
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError('Expected a JSON object per row')
            rows.append(row)
    return rows


def write_jsonl(path, rows):
    """Write staged evidence as JSON objects, with explicit non-approval flags."""
    with Path(path).open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps({**row, 'trainingDataApproved': False, 'databaseImportApproved': False}, ensure_ascii=False, allow_nan=False) + '\n')


def source_id(value):
    """Preserve exact source identifiers without guessing aliases or numeric padding."""
    if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value).strip():
        return str(value)
    raise ValueError(f'Invalid source identifier: {value!r}')


def recheck(root, hashes):
    """Reject changes to input files made while staging a report."""
    for name, expected in hashes.items():
        if digest(local_file(root, name)) != expected:
            raise ValueError(f'Source changed during processing: {name}')
