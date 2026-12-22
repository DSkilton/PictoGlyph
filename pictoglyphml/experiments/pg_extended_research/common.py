from __future__ import annotations

import csv
import hashlib
import json
import platform
import re
import sys
from pathlib import Path

import numpy as np

REQUIRED = {'id', 'image_path', 'sha256', 'label', 'group', 'partition', 'training_approved'}
DEVELOPMENT = {'train', 'validation'}
PARTITIONS = DEVELOPMENT | {'test'}
HEX = re.compile(r'^[0-9a-f]{64}$')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(path, expected):
    if not HEX.fullmatch(expected.lower()) or sha(path) != expected.lower():
        raise ValueError(f'SHA-256 mismatch: {path}')


def json_write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n', encoding='utf8')
    tmp.replace(path)


def csv_write(path, rows, fields):
    with Path(path).open('x', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def fresh(output, manifest):
    output, manifest = Path(output).resolve(), Path(manifest).resolve()
    if output.is_relative_to(manifest.parent):
        raise ValueError('Use a new output directory outside the release directory.')
    output.mkdir(parents=True, exist_ok=False)
    return output


def load_release(manifest, expected_hash, analysis_only=False):
    verify(manifest, expected_hash)
    rows = read_csv(manifest)
    if not rows or not REQUIRED <= rows[0].keys():
        raise ValueError(f'Release must contain {sorted(REQUIRED)}.')
    ids, hashes, groups = set(), set(), {}
    for r in rows:
        for k in REQUIRED:
            r[k] = (r[k] or '').strip()
        r['sha256'] = r['sha256'].lower()
        if not r['id'] or not r['group'] or not r['image_path'] or not HEX.fullmatch(r['sha256']) or r['partition'] not in PARTITIONS:
            raise ValueError(f'Invalid identity, group, path, checksum or partition: {r["id"]}')
        if r['id'] in ids or r['sha256'] in hashes:
            raise ValueError('Duplicate identifier or image SHA-256 in release.')
        ids.add(r['id'])
        hashes.add(r['sha256'])
        if groups.setdefault(r['group'], r['partition']) != r['partition']:
            raise ValueError(f'Group leakage: {r["group"]}')
        if r['partition'] in DEVELOPMENT and not (r['training_approved'].lower() == 'true' or (analysis_only and r.get('analysis_approved', '').lower() == 'true')):
            raise ValueError(f'Unapproved development record: {r["id"]}')
    if not DEVELOPMENT <= {r['partition'] for r in rows}:
        raise ValueError('Both train and validation partitions are required.')
    return rows


def safe_image(root, row, check=True):
    root = Path(root).resolve(strict=True)
    path = (root / row['image_path']).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Image outside approved root: {row["id"]}')
    if check:
        verify(path, row['sha256'])
    return path


def sampled(rows, limit, seed):
    if limit < 1:
        raise ValueError('Sample limit must be positive.')
    if len(rows) <= limit:
        return list(rows)
    ids = np.sort(np.random.default_rng(seed).choice(len(rows), limit, replace=False))
    return [rows[i] for i in ids]


def normalise(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Vectors must be a finite two-dimensional numeric matrix.')
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if (norm <= 1e-12).any() or not np.isfinite(norm).all():
        raise ValueError('Zero-norm or invalid vector.')
    return x / norm


def environment():
    import sklearn
    return {'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__, 'scikit_learn': sklearn.__version__, 'code_sha256': {p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}}


def run_config(args, output, extra=None):
    cfg = {k: v for k, v in vars(args).items() if k != 'handler'}
    cfg.update(environment())
    cfg.update(extra or {})
    cfg['reserved_test_evaluated'] = False
    json_write(output / 'configuration.json', cfg)
