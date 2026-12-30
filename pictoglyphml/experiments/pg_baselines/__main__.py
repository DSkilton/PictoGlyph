from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

from pictoglyphml.configuration.learning import DEFAULT_SEED
from ..pg_extended_research import common
from .evaluation import evaluate
from .inputs import development, encode_context, freeze_images, load_vectors, reviewed_context


def arguments(argv=None):
    parser = argparse.ArgumentParser(description='Compare classifiers on a fixed development split using frozen image vectors.')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--release-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image-root', type=Path, help='Freeze D1 vectors from approved development images once.')
    source.add_argument('--vectors', type=Path, help='Use a development-only NPZ containing ids and vectors.')
    parser.add_argument('--vectors-sha256')
    parser.add_argument('--profile', help='Identify the image-only encoder and preprocessing for external archives.')
    parser.add_argument('--context', type=Path, help='Reviewed context CSV for the paired forest comparison.')
    parser.add_argument('--context-sha256')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if bool(args.vectors) != bool(args.vectors_sha256) or (args.image_root and args.profile):
        parser.error('Use --vectors with --vectors-sha256. Only external vectors take --profile.')
    if bool(args.context) != bool(args.context_sha256):
        parser.error('Use --context with --context-sha256.')
    return args


def run(args):
    release = args.release_sha256.lower()
    train, validation = development(args.manifest, release)
    rows = train + validation
    context, coverage = None, None
    if args.context:
        records = reviewed_context(args.context, args.context_sha256, rows)
        context, coverage = encode_context(records, len(train))
        common.verify(args.context, args.context_sha256)
    if args.vectors:
        images, profile = load_vectors(args.vectors, args.vectors_sha256, rows, release, args.profile)
        common.verify(args.vectors, args.vectors_sha256)
    output = common.fresh(args.output, args.manifest)
    if args.image_root:
        images, profile = freeze_images(args.image_root, rows, release, output / 'vectors.npz')
    common.verify(args.manifest, release)
    report, details = evaluate(train, validation, images, context, args.seed)
    predictions = output / 'validation_predictions.csv'
    common.csv_write(predictions, details, list(details[0]))
    versions = {key: version(key) for key in ('numpy', 'Pillow', 'scikit-learn', 'scipy', 'threadpoolctl')}
    code = {path.name: common.sha(path) for path in sorted(Path(__file__).parent.glob('*.py'))}
    report.update(
        release_sha256=release, profile=profile, vectors_sha256=args.vectors_sha256 or common.sha(output / 'vectors.npz'),
        context_sha256=args.context_sha256, context=coverage, predictions_sha256=common.sha(predictions),
        versions={'python': platform.python_version(), **versions}, code_sha256={**code, 'common.py': common.sha(common.__file__)},
    )
    common.json_write(output / 'metrics.json', report)
    return report


def main(argv=None):
    report = run(arguments(argv))
    print(f"Predicting manifest field 'label' ({report['target']['meaning']}). {report['target']['accuracy']}", file=sys.stderr)
    print(json.dumps({name: result['metrics'] for name, result in report['models'].items()}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
