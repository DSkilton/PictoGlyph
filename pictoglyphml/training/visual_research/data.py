from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from pictoglyphml.configuration import learning as C

REQUIRED = {'id', 'image_path', 'sha256', 'label', 'group', 'partition', 'material', 'representation', 'training_approved'}
PARTITIONS = {C.TRAIN_PARTITION, C.VALIDATION_PARTITION, C.TEST_PARTITION}


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def image_path(root, relative):
    path = (Path(root).resolve() / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f'Image outside root: {relative}')
    return path


def load_release(manifest, root, expected_hash):
    if sha256(manifest) != expected_hash.lower():
        raise ValueError('Release manifest checksum mismatch')
    with Path(manifest).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED <= set(reader.fieldnames or []):
            raise ValueError(f'Missing required release fields: {REQUIRED - set(reader.fieldnames or [])}')
        rows = list(reader)
    ids, hashes, groups = set(), set(), {}
    for row in rows:
        if any(not row[k].strip() for k in ('id', 'image_path', 'sha256', 'label', 'group', 'partition')):
            raise ValueError('Empty required identifier or label')
        if row['training_approved'].strip().lower() != 'true':
            raise ValueError(f'Unapproved row: {row["id"]}')
        if row['partition'] not in PARTITIONS:
            raise ValueError('Unknown partition')
        digest = row['sha256'].lower()
        if row['id'] in ids or digest in hashes:
            raise ValueError('Duplicate ID or exact image bytes in release')
        ids.add(row['id'])
        hashes.add(digest)
        if groups.setdefault(row['group'], row['partition']) != row['partition']:
            raise ValueError('Group leakage across partitions')
        path = image_path(root, row['image_path'])
        if sha256(path) != digest:
            raise ValueError(f'Image checksum mismatch: {row["id"]}')
    if {r['partition'] for r in rows} != PARTITIONS:
        raise ValueError('Train, validation and test partitions required')
    return rows


def prepare_image(path, size=96, variant='rgb'):
    with Image.open(path) as source:
        if source.width * source.height > C.MAX_IMAGE_PIXELS:
            raise ValueError('Image exceeds pixel limit')
        image = ImageOps.exif_transpose(source).convert('RGBA')
        white = Image.new('RGBA', image.size, 'white')
        white.alpha_composite(image)
        image = white.convert('RGB')
    if variant == 'gray':
        image = ImageOps.grayscale(image).convert('RGB')
    elif variant != 'rgb':
        raise ValueError('Unsupported image variant')
    image = ImageOps.contain(image, (size, size), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (size, size), 'white')
    canvas.paste(image, ((size-image.width)//2, (size-image.height)//2))
    return torch.from_numpy(np.array(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0)


class GlyphDataset(Dataset):
    def __init__(self, rows, root, classes, size=96, variant='rgb'):
        self.rows, self.root, self.classes, self.size, self.variant = rows, root, classes, size, variant

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return prepare_image(image_path(self.root, row['image_path']), self.size, self.variant), self.classes.get(row['label'], -1)
