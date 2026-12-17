from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import PIL
import torch
from torch.utils.data import Dataset

from pictoglyphml.evaluation.extension.core import digest
from pictoglyphml.training.visual_research import data
from pictoglyphml.configuration import learning


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def row_identity(rows):
    if not rows or any(r['partition'] not in ('train', 'validation') for r in rows):
        raise ValueError('Only development images may be cached')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate image IDs')
    return identity([{k: r[k] for k in ('id', 'sha256', 'image_path', 'label', 'group', 'partition')} for r in rows])


def preprocessing_identity(size):
    return {'size': size, 'variant': 'rgb', 'dtype': 'uint8', 'preprocessor': digest(data.__file__), 'settings': digest(learning.__file__), 'pillow': PIL.__version__, 'numpy': np.__version__, 'torch': str(torch.__version__)}


def restore_pixels(pixels):
    return torch.from_numpy(np.asarray(pixels, dtype=np.float32) / np.float32(255))


def encode_pixels(tensor):
    array = tensor.detach().cpu().numpy()
    if array.dtype != np.float32 or not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError('Unexpected preprocessing output')
    pixels = np.rint(array * np.float32(255)).astype(np.uint8)
    if not torch.equal(restore_pixels(pixels), tensor.cpu()):
        raise ValueError('UInt8 roundtrip changes original tensor')
    return pixels


def build_cache(rows, image_root, output, size, manifest_sha):
    output = Path(output).resolve()
    fingerprint = row_identity(rows)
    if size < 1 or output.exists():
        raise ValueError('Cache requires a fresh output directory and positive size')
    output.parent.mkdir(parents=True, exist_ok=True)
    required = len(rows) * 3 * size * size
    if shutil.disk_usage(output.parent).free < required + 64 * 1024**2:
        raise ValueError('Insufficient free disk space for cache')
    temporary = Path(tempfile.mkdtemp(prefix=output.name + '.partial-', dir=output.parent))
    try:
        filename = temporary / 'pixels.npy'
        pixels = np.lib.format.open_memmap(filename, mode='w+', dtype=np.uint8, shape=(len(rows), 3, size, size))
        for i, row in enumerate(rows):
            source = data.image_path(image_root, row['image_path']).read_bytes()
            if hashlib.sha256(source).hexdigest() != row['sha256'].lower():
                raise ValueError(f'Image checksum mismatch: {row["id"]}')
            pixels[i] = encode_pixels(data.prepare_image(io.BytesIO(source), size, 'rgb'))
            if (i + 1) % 10000 == 0:
                print(f'Cached {i + 1:,}/{len(rows):,}', flush=True)
        pixels.flush()
        del pixels
        with filename.open('rb') as stream:
            os.fsync(stream.fileno())
        metadata = {'schema': 1, 'manifest_sha256': manifest_sha, 'rows_sha256': fingerprint, 'count': len(rows), 'preprocessing': preprocessing_identity(size), 'pixels_sha256': digest(filename), 'test_evaluated': False}
        with (temporary / 'cache.json').open('x') as stream:
            json.dump(metadata, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        if output.exists():
            raise FileExistsError(output)
        temporary.rename(output)
        return metadata
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


class ImageCache:
    def __init__(self, path, rows, size, manifest_sha):
        self.path = Path(path).resolve(strict=True)
        self.metadata = json.loads((self.path / 'cache.json').read_text())
        expected = {'schema': 1, 'manifest_sha256': manifest_sha, 'rows_sha256': row_identity(rows), 'count': len(rows), 'preprocessing': preprocessing_identity(size), 'test_evaluated': False}
        if any(self.metadata.get(k) != v for k, v in expected.items()):
            raise ValueError('Cache provenance mismatch')
        if digest(self.path / 'pixels.npy') != self.metadata['pixels_sha256']:
            raise ValueError('Cache bytes changed')
        pixels = np.load(self.path / 'pixels.npy', mmap_mode='r', allow_pickle=False)
        if pixels.shape != (len(rows), 3, size, size) or pixels.dtype != np.uint8:
            raise ValueError('Cache shape or dtype mismatch')
        self.index = {r['id']: (i, identity(r)) for i, r in enumerate(rows)}

    def dataset(self, rows, classes):
        indices = []
        for row in rows:
            if row['partition'] not in ('train', 'validation') or row['id'] not in self.index:
                raise ValueError('Row outside development cache')
            index, expected = self.index[row['id']]
            if identity(row) != expected:
                raise ValueError('Cached row metadata differs')
            indices.append(index)
        return CachedGlyphDataset(self.path / 'pixels.npy', indices, [classes.get(r['label'], -1) for r in rows])


class CachedGlyphDataset(Dataset):
    def __init__(self, filename, indices, labels):
        self.filename, self.indices, self.labels = filename, indices, labels
        self._pixels = None

    def __getstate__(self):
        return dict(self.__dict__, _pixels=None)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if self._pixels is None:
            self._pixels = np.load(self.filename, mmap_mode='r', allow_pickle=False)
        return restore_pixels(self._pixels[self.indices[index]]), self.labels[index]
