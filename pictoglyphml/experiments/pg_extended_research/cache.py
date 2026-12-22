from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

from .common import normalise, read_csv, sampled, verify


def cohort(args, rows):
    verify(args.vectors, args.vectors_sha256)
    path = Path(args.vectors)
    if path.suffix == '.npy':
        if not args.vector_index or not args.vector_index_sha256:
            raise ValueError('Memory-mapped NPY requires a checksum-pinned vector index CSV.')
        verify(args.vector_index, args.vector_index_sha256)
        index = read_csv(args.vector_index)
        ids = [r[args.cache_key] for r in index]
        vec = np.load(path, mmap_mode='r', allow_pickle=False)
    elif path.suffix == '.npz':
        with zipfile.ZipFile(path) as z:
            uncompressed = sum(i.file_size for i in z.infolist())
        if uncompressed > args.max_npz_gib * 1024**3:
            raise ValueError('NPZ exceeds decompression budget; export NPY + index CSV and use mmap.')
        with np.load(path, allow_pickle=False) as z:
            key = args.cache_key
            if key not in z or 'vectors' not in z:
                raise ValueError(f'NPZ must contain {key!r} and vectors.')
            ids = z[key].astype(str).tolist()
            reserved = {r[args.manifest_key] for r in rows if r['partition'] == 'test'}
            if reserved.intersection(ids):
                raise ValueError('Reserved test vectors in NPZ; export a development-only cache.')
            vec = z['vectors']
    else:
        raise ValueError('Expected .npy or .npz embedding file.')
    if vec.ndim != 2 or vec.shape[0] != len(ids) or len(set(ids)) != len(ids):
        raise ValueError('Incompatible vector shape or duplicate vector keys.')
    reserved = {r[args.manifest_key] for r in rows if r['partition'] == 'test'}
    if reserved.intersection(ids):
        raise ValueError('Reserved test vector IDs present; use a development-only cache.')
    lookup = {v: i for i, v in enumerate(ids)}
    eligible = [r for r in rows if r['partition'] != 'test' and r[args.manifest_key] in lookup]
    tr = sampled([r for r in eligible if r['partition'] == 'train'], args.max_train, args.seed)
    va = sampled([r for r in eligible if r['partition'] == 'validation'], args.max_validation, args.seed + 1)
    if len(tr) < 3 or len(va) < 2:
        raise ValueError('Insufficient eligible training or validation vectors.')
    selected = tr + va
    x = normalise(vec[[lookup[r[args.manifest_key]] for r in selected]])
    audit = {'cache_rows': len(ids), 'eligible_matched': len(eligible), 'eligible_train_sample': len(tr), 'eligible_validation_sample': len(va), 'dimension': x.shape[1], 'profile': args.profile, 'excluded_development_without_vectors': sum(r['partition'] != 'test' for r in rows) - len(eligible)}
    return tr, va, x[:len(tr)], x[len(tr):], audit
