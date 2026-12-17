from __future__ import annotations

import math
from collections import defaultdict
from statistics import median

import torch
from ..extended.data import value

ENCODINGS = ('year', 'range')
CATEGORICAL_FIELDS = ('material', 'representation', 'region', 'period')
YEAR_SCALE = 100.0


def dates(record):
    start, end = (value(record, key) for key in ('date_start', 'date_end'))
    if not start or not end:
        return None
    start, end = int(start), int(end)
    if start > end or not -100000 <= start <= end <= 100000:
        raise ValueError('Invalid chronology')
    return (start + end) / 2, end - start


class ChronologyEncoder:
    def __init__(self, train, validation, context, encoding):
        if encoding not in ENCODINGS:
            raise ValueError('Unsupported chronology encoding')
        self.encoding, self.context = encoding, context
        self.fields = {}
        by_group = {}
        for row in train + validation:
            record = context.get(row['id'], {})
            signature = tuple(value(record, k) for k in (*CATEGORICAL_FIELDS, 'date_start', 'date_end'))
            group = row['group']
            if by_group.setdefault(group, signature) != signature:
                raise ValueError(f'Inconsistent document context: {group}')
        train_groups = {r['group']: context.get(r['id'], {}) for r in train}
        val_groups = {r['group']: context.get(r['id'], {}) for r in validation}
        if set(train_groups) & set(val_groups):
            raise ValueError('Document crosses partitions')
        known = [d for record in train_groups.values() if (d := dates(record)) is not None]
        known_val = [d for record in val_groups.values() if (d := dates(record)) is not None]
        if len({d[0] for d in known}) < 2 or not known_val:
            raise ValueError('Need varying training chronology and known validation chronology')
        self.center = float(median(d[0] for d in known))
        for field in CATEGORICAL_FIELDS:
            values = {value(r, field) for r in train_groups.values()}
            if len(values) > 1 and values - {''}:
                self.fields[field] = {v: i + 1 for i, v in enumerate(sorted(values - {''}))}
        self.dimension = sum(len(v) + 1 for v in self.fields.values()) + (3 if encoding == 'range' else 2)
        self.fit = {'encoding': encoding, 'center_year': self.center, 'year_scale': YEAR_SCALE, 'categorical_vocab': self.fields, 'train_documents': len(train_groups), 'validation_documents': len(val_groups), 'dated_train_documents': len(known), 'dated_validation_documents': len(known_val), 'nonzero_train_ranges': sum(d[1] > 0 for d in known), 'nonzero_validation_ranges': sum(d[1] > 0 for d in known_val), 'date_semantics': 'reviewed catalogue edition chronology, not composition date; width is recorded interval, not calibrated uncertainty'}

    def encode(self, rows):
        result = torch.zeros((len(rows), self.dimension), dtype=torch.float32)
        offset = 0
        for field, vocab in self.fields.items():
            indices = torch.tensor([vocab.get(value(self.context.get(row['id'], {}), field), 0) for row in rows], dtype=torch.long)
            result[torch.arange(len(rows)), offset + indices] = 1
            offset += len(vocab) + 1
        values = []
        for row in rows:
            date = dates(self.context.get(row['id'], {}))
            if date is None:
                values.append([0., 0., 0.] if self.encoding == 'range' else [0., 0.])
            else:
                midpoint, width = date
                vals = [(midpoint - self.center) / YEAR_SCALE, 1.]
                if self.encoding == 'range':
                    vals.append(math.log1p(width) / math.log1p(YEAR_SCALE))
                values.append(vals)
        result[:, offset:] = torch.tensor(values, dtype=torch.float32).reshape(len(rows), -1)
        return result


def shuffle_documents(rows, matrix, seed):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['group']].append(i)
    names = sorted(groups)
    if len(names) < 2:
        raise ValueError('Document shuffle requires at least two groups per partition')
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(names), generator=generator).tolist()
    result = matrix.clone()
    mapping = {}
    for i, index in enumerate(order):
        target, source = names[index], names[order[(i + 1) % len(names)]]
        result[groups[target]] = matrix[groups[source][0]]
        mapping[target] = source
    return result, mapping
