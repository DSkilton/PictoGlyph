from __future__ import annotations

import csv
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction import DictVectorizer

from ..pg_extended_research.common import load_release, normalise, sha, verify

CATEGORIES = ('location', 'material', 'route')
CONTEXT_COLUMNS = {'id', 'sha256', 'reviewer', 'evidence', 'date_start', 'date_end', *CATEGORIES}
MISSING = {'', 'unknown', 'uncertain', 'none', 'null', 'n/a', 'not recorded'}


def development(manifest, expected, *, symbol_task=True):
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        columns = next(csv.reader(stream), [])
    if len(columns) != len(set(columns)):
        raise ValueError('Duplicate release columns')
    rows = load_release(manifest, expected)
    ownership = {}
    for row in rows:
        if None in row or None in row.values():
            raise ValueError('Malformed release row')
        for key in ('image_path', 'duplicate_cluster', 'sequence_id'):
            value = row.get(key, '').strip()
            if value.casefold() not in MISSING and ownership.setdefault((key, value), row['partition']) != row['partition']:
                raise ValueError(f'Cross-partition {key}')
    train = [r for r in rows if r['partition'] == 'train']
    validation = [r for r in rows if r['partition'] == 'validation']
    if any(not r['label'] for r in train + validation):
        raise ValueError('Every development record needs a label')
    if len({row.get('label_kind', '').strip() for row in train + validation}) > 1:
        raise ValueError('All development labels must describe the same prediction target')
    labels = {r['label'] for r in train}
    if symbol_task and (len(labels) < 2 or not labels.intersection(r['label'] for r in validation)):
        raise ValueError('Need two training labels and at least one supported validation query')
    return train, validation


def freeze_images(root, rows, release_sha256, destination):
    from pictoglyphml.service.app.services import language_embedding

    root = root.resolve(strict=True)
    vectors = np.empty((len(rows), language_embedding.DIMENSION), dtype=np.float32)
    for i, row in enumerate(rows):
        sample = language_embedding.read_sample(row['image_path'], root=root)
        if sample.sha256 != row['sha256']:
            raise ValueError(f'Image checksum mismatch for {row["id"]}')
        vectors[i] = sample.vector
    profile = f'D1 {language_embedding.ENCODER} {sha(language_embedding.__file__)}'
    np.savez_compressed(destination, ids=[r['id'] for r in rows], vectors=vectors, release_sha256=release_sha256, profile=profile)
    return normalise(vectors), profile


def load_vectors(path, expected, rows, release_sha256, profile):
    verify(path, expected)
    with ZipFile(path) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > 2 * 1024**3:
            raise ValueError('NPZ exceeds the 2 GiB decompression budget')
    with np.load(path, allow_pickle=False) as data:
        if not {'ids', 'vectors'} <= set(data.files):
            raise ValueError('Expected ids and vectors in development archive')
        if 'release_sha256' in data and data['release_sha256'].item() != release_sha256:
            raise ValueError('Vector release checksum mismatch')
        if 'profile' in data:
            stored = data['profile'].item()
            if profile and stored != profile:
                raise ValueError('Vector profile mismatch')
            profile = stored
        if not isinstance(profile, str) or not profile.strip():
            raise ValueError('Specify --profile for external vectors without a stored image encoder profile')
        ids = data['ids']
        if ids.ndim != 1 or ids.dtype.kind not in 'US':
            raise ValueError('Vector IDs must be a one-dimensional string array')
        index = {key: i for i, key in enumerate(ids.astype(str).tolist())}
        if len(index) != len(ids) or set(index) != {r['id'] for r in rows}:
            raise ValueError('Vector IDs must cover train and validation exactly once, with no test or unknown IDs')
        vectors = data['vectors']
        if vectors.ndim != 2 or len(vectors) != len(ids) or vectors.dtype.kind not in 'fiu':
            raise ValueError('Expected one real vector per ID')
        return normalise(vectors[[index[row['id']] for row in rows]]), profile


def clean(value):
    stripped = value.strip()
    return '' if stripped.casefold() in MISSING else stripped


def reviewed_context(path, expected, rows):
    verify(path, expected)
    allowed = {r['id']: r for r in rows}
    context, groups = {}, {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if set(fields) != CONTEXT_COLUMNS or len(fields) != len(CONTEXT_COLUMNS):
            raise ValueError(f'Expected reviewed context columns {sorted(CONTEXT_COLUMNS)}')
        for row in reader:
            if None in row or None in row.values():
                raise ValueError('Malformed context row')
            identity = row['id']
            source = allowed.get(identity)
            if not source or identity in context or source['sha256'] != row['sha256'].lower():
                raise ValueError('Unknown, reserved, duplicate or hash-mismatched context record')
            if not clean(row['reviewer']) or not clean(row['evidence']):
                raise ValueError('Context requires reviewer and evidence')
            values = {field: value for field in CATEGORIES if (value := clean(row[field]))}
            start, end = clean(row['date_start']), clean(row['date_end'])
            if start or end:
                if not start or not end or not -100000 <= int(start) <= int(end) <= 100000:
                    raise ValueError('Expected a valid, ordered context date range')
                values.update(midpoint=(int(start) + int(end)) / 2, width=int(end) - int(start), dated=1)
            if groups.setdefault(source['group'], values) != values:
                raise ValueError('Conflicting context within a document group')
            context[identity] = values
    return [context.get(r['id'], {}) for r in rows]


def context_coverage(records, train_count, *, require_complete=True):
    train, validation = records[:train_count], records[train_count:]
    coverage = {}
    for field in ('midpoint', *CATEGORIES):
        known = {r[field] for r in train if field in r}
        if require_complete and not known:
            raise ValueError(f'No reviewed training values for {field}')
        counts = {'train': sum(field in r for r in train), 'validation': sum(field in r for r in validation)}
        if field in CATEGORIES:
            if len(known) > 512:
                raise ValueError(f'Excessive context cardinality for {field}')
            counts['validation_unseen'] = sum(field in r and r[field] not in known for r in validation)
        coverage[field] = counts
    if require_complete and not any(validation):
        raise ValueError('No reviewed validation context')
    return coverage


def encode_context(records, train_count):
    coverage = context_coverage(records, train_count)
    encoder = DictVectorizer(dtype=np.float32, sparse=False)
    encoder.fit(records[:train_count])
    matrix = encoder.transform(records)
    return matrix, {'coverage': coverage, 'columns': matrix.shape[1]}
