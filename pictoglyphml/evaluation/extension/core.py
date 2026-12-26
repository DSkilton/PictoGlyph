from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

SEED = 17
HISTORICAL = 'hiragana-v1-approved'
MANIFEST_SHA = 'a74c9130ce7179cc1406bd6315d7d6cb148aa4914b560cd1e32529fd658907c7'
DEVELOPMENT = {'train', 'validation'}
FREQUENCY_BOUNDS = (10, 100, 1000, 5000)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def development(rows):
    selected = [r for r in rows if r['partition'] in DEVELOPMENT]
    if not selected or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Missing data or duplicate manifest ID')
    groups, hashes = {}, {}
    for row in rows:
        part = row['partition']
        if part not in DEVELOPMENT | {'test'} or not row['group'] or len(row['sha256']) != 64 or groups.setdefault(row['group'], part) != part or hashes.setdefault(row['sha256'], part) != part:
            raise ValueError('Invalid partition, hash or group overlap')
    return selected


def manifest(root):
    path = Path(root) / 'releases' / HISTORICAL / 'manifest.csv'
    if digest(path) != MANIFEST_SHA:
        raise ValueError('Frozen historical manifest changed')
    return path, development(read_csv(path))


def metrics(ranks, rows):
    ranks = np.asarray(ranks)
    if len(ranks) != len(rows) or not len(rows) or (ranks < 0).any():
        raise ValueError('Invalid rank evidence')
    def macro(field):
        sums, counts = Counter(), Counter()
        for rank, row in zip(ranks, rows):
            counts[row[field]] += 1
            sums[row[field]] += int(rank == 1)
        return float(np.mean([sums[k] / v for k, v in counts.items()]))
    return {'queries': len(rows), 'unsupported': int((ranks == 0).sum()), 'top_1': float((ranks == 1).mean()), 'top_5': float(((ranks > 0) & (ranks <= 5)).mean()), 'mrr': float((np.where(ranks > 0, 1 / np.maximum(ranks, 1), 0)).mean()), 'balanced_top_1': macro('label'), 'macro_document_top_1': macro('group')}


def band(n):
    low = 0
    for high in FREQUENCY_BOUNDS:
        if n < high:
            return f'{low}-{high-1}'
        low = high
    return f'{low}+'


def output_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path
