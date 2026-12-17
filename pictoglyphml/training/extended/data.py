from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn import functional as F
from pictoglyphml.training.visual_research.data import image_path, prepare_image, sha256

FIELDS = ('material', 'representation', 'region', 'period', 'date_start', 'date_end')
MISSING = {'', 'unknown', 'uncertain', 'none', 'null', 'n/a', 'not recorded'}
MODES = ('control', 'geometric-control', 'geometric', 'weighted', 'focal', 'balanced', 'transfer', 'hierarchical', 'metadata', 'fusion', 'shuffled', 'missing', 'feedback')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def value(row, key):
    raw = str(row.get(key) or '').strip()
    return '' if raw.casefold() in MISSING else raw


class ContextEncoder:
    def __init__(self, train, validation, context):
        self.fields = {}
        for field in FIELDS:
            values = sorted({value(context.get(r['id'], {}), field) for r in train} - {''})
            if values and len({value(context.get(r['id'], {}), field) for r in train}) > 1:
                if len(values) > 512:
                    raise ValueError(f'Excessive context cardinality: {field}')
                self.fields[field] = {v: i + 1 for i, v in enumerate(values)}
        if not self.fields or not any(value(context.get(r['id'], {}), f) in vocab for r in validation for f, vocab in self.fields.items()):
            raise ValueError('No varying, usable reviewed train/validation context; metadata experiment blocked')
        self.context = context
        self.dimension = sum(len(v) + 1 for v in self.fields.values())

    def encode(self, rows):
        matrix = torch.zeros(len(rows), self.dimension)
        offset = 0
        for field, vocab in self.fields.items():
            indices = torch.tensor([vocab.get(value(self.context.get(r['id'], {}), field), 0) for r in rows])
            matrix[torch.arange(len(rows)), offset + indices] = 1
            offset += len(vocab) + 1
        return matrix


def load_context(path, rows):
    allowed = {r['id']: r for r in rows if r['partition'] != 'test'}
    context = {}
    for record in read_csv(path):
        identifier = record['id']
        if identifier not in allowed or identifier in context or record['sha256'] != allowed[identifier]['sha256']:
            raise ValueError('Context contains unknown, duplicate, held-out or mismatched image')
        if not value(record, 'reviewer') or not value(record, 'evidence'):
            raise ValueError('Every supplied context row needs reviewer and evidence')
        for field in ('date_start', 'date_end'):
            if value(record, field) and not -100000 <= int(value(record, field)) <= 100000:
                raise ValueError('Invalid context date')
        if value(record, 'date_start') and value(record, 'date_end') and int(record['date_start']) > int(record['date_end']):
            raise ValueError('Reversed dates')
        context[identifier] = record
    return context


class DevelopmentDataset(Dataset):
    def __init__(self, rows, root, classes, size, variant, sounds, context=None, images=True):
        self.rows, self.root, self.classes, self.size, self.variant = rows, root, classes, size, variant
        self.sounds, self.context, self.images = sounds, context, images

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = prepare_image(image_path(self.root, row['image_path']), self.size, self.variant) if self.images else torch.empty(0)
        metadata = self.context[index] if self.context is not None else torch.empty(0)
        return image, self.classes.get(row['label'], -1), self.sounds.get(row.get('sound_unicode', ''), -1), metadata


def geometric(images, generator):
    random = torch.rand((len(images), 5), generator=generator, device=images.device) * 2 - 1
    angle = random[:, 0] * math.radians(10)
    scale = 1 + random[:, 1] * .10
    shear = random[:, 2] * math.tan(math.radians(5))
    c, s = angle.cos() / scale, angle.sin() / scale
    theta = torch.stack((c, -s + shear, random[:, 3] * .10, s, c, random[:, 4] * .10), dim=1).reshape(-1, 2, 3)
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return 1 - F.grid_sample(1 - images, grid, align_corners=False, padding_mode='zeros')


def class_weights(targets, classes):
    counts = torch.bincount(targets, minlength=classes).float()
    if (counts == 0).any():
        raise ValueError('Training class missing')
    weights = counts.rsqrt()
    return weights / ((weights * counts).sum() / counts.sum())
