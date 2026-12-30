"""Build and run a small, entirely synthetic D1 example."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from ..pg_extended_research.common import csv_write, sha
from .__main__ import arguments, run


def create_example(root):
    release = root / 'release'
    release.mkdir(parents=True, exist_ok=False)
    rows, context = [], []
    rng = np.random.default_rng(17)
    for i in range(36):
        group = i // 2
        kind = group % 3
        pixels = rng.integers(220, 256, (24, 24), dtype=np.uint8)
        offset = int(rng.integers(4, 16))
        if kind == 0:
            pixels[3:21, offset:offset + 3] = 0
        elif kind == 1:
            pixels[offset:offset + 3, 3:21] = 0
        else:
            pixels[3:21, offset:offset + 3] = 0
            pixels[offset:offset + 3, 3:21] = 0
        path = release / f'{i}.png'
        Image.fromarray(pixels).save(path)
        row = dict(id=str(i), image_path=path.name, group=f'g{group}', sha256=sha(path), label=f'shape-{kind}',
                   label_kind='synthetic shape (vertical bar, horizontal bar or cross)',
                   partition='train' if i < 24 else 'validation', training_approved='true')
        rows.append(row)
        year = -1200 + 10 * group
        context.append(dict(id=str(i), sha256=row['sha256'], date_start=year, date_end=year + 5,
                            location=f'site-{group % 4}', material=('clay', 'stone')[group % 2], route=f'route-{group % 5}',
                            reviewer='synthetic', evidence='Generated example only'))
    rows.append(dict(id='held', image_path='never-open.png', sha256='f' * 64, label='', group='reserved',
                     partition='test', training_approved='false'))
    manifest, sidecar = release / 'manifest.csv', root / 'context.csv'
    csv_write(manifest, rows, list(rows[0]))
    csv_write(sidecar, context, list(context[0]))
    return ['--manifest', str(manifest), '--release-sha256', sha(manifest), '--image-root', str(release),
            '--context', str(sidecar), '--context-sha256', sha(sidecar), '--output', str(root / 'results')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = run(arguments(create_example(args.output)))
    print('Synthetic validation only. Predicting', report['target']['meaning'])
    for name, model in report['models'].items():
        print(name, model['metrics'])


if __name__ == '__main__':
    main()
