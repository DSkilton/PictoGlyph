from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath


@dataclass(frozen=True)
class ImageReference:
    path: str
    sha256: str

    def __post_init__(self):
        p = PurePosixPath(self.path)
        if not self.path or p.is_absolute() or '..' in p.parts or '\\' in self.path or ':' in self.path:
            raise ValueError('Use a safe relative POSIX image path')
        if not re.fullmatch(r'[0-9a-f]{64}', self.sha256):
            raise ValueError('Invalid SHA-256')


@dataclass(frozen=True)
class Metadata:
    material: str | None = None
    region: str | None = None
    period: str | None = None
    representation: str | None = None
    date_start: int | None = None
    date_end: int | None = None
    reviewed_description: str | None = None

    def __post_init__(self):
        for field in ('material', 'region', 'period', 'representation', 'reviewed_description'):
            value = getattr(self, field)
            if value is not None and not isinstance(value, str):
                raise ValueError(f'{field} must be text or null')
        for value in (self.date_start, self.date_end):
            if value is not None and (type(value) is not int or not -100000 <= value <= 100000):
                raise ValueError('Dates must be integer signed years or null')
        if self.date_start is not None and self.date_end is not None and self.date_start > self.date_end:
            raise ValueError('Invalid date range')


@dataclass(frozen=True)
class ObservationInput:
    observation_id: str
    images: tuple[ImageReference, ...]
    metadata: Metadata
    group: str
    partition: str
    training_approved: bool
    label: str | None = None

    def __post_init__(self):
        if not self.observation_id or not self.group or not self.images:
            raise ValueError('Observation ID, group and at least one sign crop required')
        if self.partition not in ('train', 'validation', 'test') or type(self.training_approved) is not bool:
            raise ValueError('Invalid release assignment')
        if len({i.sha256 for i in self.images}) != len(self.images):
            raise ValueError('Duplicate crop in observation')

    def to_json(self):
        return json.dumps({'schema_version': 1, **asdict(self)}, ensure_ascii=False, sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, value):
        record = json.loads(value)
        if record.pop('schema_version', None) != 1:
            raise ValueError('Unsupported observation schema')
        record['images'] = tuple(ImageReference(**x) for x in record['images'])
        record['metadata'] = Metadata(**record['metadata'])
        return cls(**record)


def validate_release(records):
    groups, hashes, ids = {}, {}, set()
    for r in records:
        if not r.training_approved or not r.label or r.observation_id in ids:
            raise ValueError('Unapproved, unlabelled or duplicate observation')
        ids.add(r.observation_id)
        if groups.setdefault(r.group, r.partition) != r.partition:
            raise ValueError('Group leakage across partitions')
        for im in r.images:
            if im.sha256 in hashes:
                raise ValueError('Duplicate crop across observations')
            hashes[im.sha256] = r.partition
    if not records or not any(r.partition == 'train' for r in records):
        raise ValueError('Training partition required')
