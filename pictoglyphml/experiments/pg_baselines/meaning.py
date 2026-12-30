"""Compare candidate interpretations for approved occurrences on held-out artefacts."""
from __future__ import annotations

import argparse
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

from threadpoolctl import threadpool_limits

from ..pg_extended_research import common
from . import interpretation_ranker as ranker
from . import interpretations
from .archaeological_cohort import validate_cohort
from .inputs import CATEGORIES, development, freeze_images, reviewed_context

TARGETS = interpretations.TARGETS + CATEGORIES


def overview(tasks):
    for target, task in tasks.items():
        models = task.get('models', {})
        joint = models.get('image_metadata', {})
        yield {
            'target': target, 'status': task['status'], 'training_artefacts': task['training_artefacts'],
            'reviewed_validation': task['reviewed_validation'], 'validation_artefacts': joint.get('groups'),
            **{arm + '_top1': models.get(arm, {}).get('top1') for arm in ranker.ARMS},
            **{'image_metadata_' + key: joint.get(key) for key in ('top3', 'group_macro_top1', 'ambiguous_scored',
                                                                  'ambiguous_top1', 'coverage', 'suggestion_accuracy')},
            'reason': task.get('reason'),
        }


def panel(cohort, expected):
    common.verify(cohort / 'validation.json', expected)
    audit = validate_cohort(cohort)
    train, validation = development(cohort / 'manifest.csv', audit['manifest_sha256'], symbol_task=False)
    rows = train + validation
    owners = {}
    for row in rows:
        if not row.get('observation_id') or not common.HEX.fullmatch(row.get('revision_sha256', '')):
            raise ValueError('Use a reviewed archaeological cohort with observation IDs and revisions')
        owner = row['group'], row['partition'], row['revision_sha256']
        if owners.setdefault(row['observation_id'], owner) != owner:
            raise ValueError('Observation has conflicting artefacts, partitions or revisions')
    records = reviewed_context(cohort / 'context.csv', audit['context_sha256'], rows)
    common.verify(cohort / 'validation.json', expected)
    return audit, rows, [ranker.context_values(item) for item in records]


def train_evidence(path, rows, reviews, context_rows):
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            if row['partition'] != 'train':
                continue
            key = row['id']
            evidence = {target: values[key] for target, values in reviews.items() if key in values}
            record = dict(id=key, group=row['group'], observation_id=row['observation_id'], revision_sha256=row['revision_sha256'],
                          sha256=row['sha256'], reviewed_targets=evidence, reviewed_context=context_rows.get(key))
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')


def run(cohort, cohort_sha256, reviews, reviews_sha256, output):
    cohort, reviews, output = (Path(path).resolve() for path in (cohort, reviews, output))
    if output.exists() or output.is_relative_to(cohort):
        raise ValueError('Choose a fresh output directory outside the frozen cohort')
    audit, rows, contexts = panel(cohort, cohort_sha256)
    annotations = interpretations.load(reviews, reviews_sha256, rows)
    answers = {key: {identity: item['value'] for identity, item in entries.items()} for key, entries in annotations.items()}
    for field in CATEGORIES:
        answers[field] = {row['id']: record[field] for row, record in zip(rows, contexts, strict=True) if field in record}
    context_rows = {row['id']: row for row in common.read_csv(cohort / 'context.csv')}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.interpretations-', dir=output.parent) as temp:
        stage = Path(temp)
        vectors = stage / 'vectors.npz'
        images, profile = freeze_images(cohort, rows, audit['manifest_sha256'], vectors)
        companions = ranker.companion_images(rows, images)
        train_evidence(stage / 'training_evidence.jsonl', rows, annotations, context_rows)
        with (stage / 'predictions.jsonl').open('x', encoding='utf-8') as stream, threadpool_limits(limits=1):
            tasks = {name: ranker.evaluate(name, answers[name], rows, images, companions, contexts, stream) for name in TARGETS}
        summary = list(overview(tasks))
        common.csv_write(stage / 'overview.csv', summary, list(summary[0]))
        for name, pin in [('validation.json', cohort_sha256), ('manifest.csv', audit['manifest_sha256']),
                          ('context.csv', audit['context_sha256']), ('provenance.json', audit['provenance_sha256'])]:
            common.verify(cohort / name, pin)
        common.verify(reviews, reviews_sha256)
        report = dict(targets=tasks, image_profile=profile, nearest_artefacts=ranker.NEIGHBOURS,
                      score='Share of similarity-weighted votes. Not a calibrated probability.',
                      unit='One approved sign occurrence. The companion view uses other approved images in the same observation, without order.',
                      cohort_sha256=cohort_sha256, reviews_sha256=reviews_sha256, manifest_sha256=audit['manifest_sha256'],
                      context_sha256=audit['context_sha256'], provenance_sha256=audit['provenance_sha256'], test_evaluated=False,
                      output_sha256={p.name: common.sha(p) for p in sorted(stage.iterdir())},
                      code_sha256={p.name: common.sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))} | {'common.py': common.sha(common.__file__)},
                      versions={k: version(k) for k in ('numpy', 'scikit-learn', 'Pillow', 'threadpoolctl')})
        common.json_write(stage / 'metrics.json', report)
        stage.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    draft = commands.add_parser('template', help='Create a blank interpretation worksheet')
    compare = commands.add_parser('run', help='Rank and score each target independently')
    for command in (draft, compare):
        command.add_argument('--cohort', type=Path, required=True)
        command.add_argument('--cohort-sha256', required=True, help='Pinned SHA-256 of validation.json')
        command.add_argument('--output', type=Path, required=True)
    compare.add_argument('--reviews', type=Path, required=True)
    compare.add_argument('--reviews-sha256', required=True)
    args = parser.parse_args(argv)
    if args.action == 'template':
        if args.output.resolve().is_relative_to(args.cohort.resolve()):
            parser.error('Write the worksheet outside the cohort')
        _, rows, _ = panel(args.cohort, args.cohort_sha256)
        count = interpretations.template(args.output, rows)
        print(json.dumps({'blank_rows': count, 'occurrences': len(rows)}))
        return
    report = run(args.cohort, args.cohort_sha256, args.reviews, args.reviews_sha256, args.output)
    for name, task in report['targets'].items():
        print(name, task['status'], 'training examples', task['training_rows'], 'reviewed validation examples', task['reviewed_validation'])


if __name__ == '__main__':
    main()
