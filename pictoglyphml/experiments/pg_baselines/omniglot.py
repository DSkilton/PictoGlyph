"""Calibrate image classifiers on the pinned four-alphabet Omniglot background panel."""
from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZipFile

from ..pg_extended_research.common import csv_write, sha
from ..pg_image_library.cohort import verify_background
from ..pg_unified.handwriting import ALPHABETS, CREDIT, SUFFIXES
from .__main__ import arguments, run


def prepare(archive, output):
    verify_background(archive)
    release = output / 'release'
    release.mkdir(parents=True, exist_ok=False)
    rows = []
    with ZipFile(archive) as source:
        for partition in ('train', 'validation'):
            for script, (folder, first, count) in ALPHABETS.items():
                for index in range(count):
                    token = f'character{index + 1:02d}'
                    for suffix in SUFFIXES[partition]:
                        name = f'{first + index:04d}_{suffix:02d}.png'
                        member = f'images_background/{folder}/{token}/{name}'
                        path = release / name
                        path.write_bytes(source.read(member))
                        rows.append(dict(id=name, image_path=name, sha256=sha(path), label=f'{script}/{token}',
                                         label_kind='character identity within a script', group=f'suffix-{suffix}', partition=partition, training_approved='true',
                                         source_member=member, source_archive=archive.name))
    manifest = release / 'manifest.csv'
    csv_write(manifest, rows, list(rows[0]))
    (release / 'CREDIT.txt').write_text(CREDIT, encoding='utf-8')
    return ['--manifest', str(manifest), '--release-sha256', sha(manifest), '--image-root', str(release),
            '--output', str(output / 'results')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = run(arguments(prepare(args.archive, args.output)))
    for name, model in report['models'].items():
        print(name, model['metrics'])


if __name__ == '__main__':
    main()
