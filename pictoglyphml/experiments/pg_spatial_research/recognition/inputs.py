"""Bind a completed restoration queue to its approved release and frozen classifier."""
import csv
import json
from itertools import chain, zip_longest
from pathlib import Path

from ...pg_extended_research import common
from ..reports.scores import collect


def _metadata(root, name):
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected a local file at {path}')
    return json.loads(path.read_text(encoding='utf8'))


def _check_classifier(root, summary, train, validation):
    path = root / 'development_cohort.csv'
    if path.is_symlink():
        raise ValueError('Expected a local classifier cohort')
    common.verify(path, summary['cohort_sha256'])
    fields = ('id', 'sha256', 'label', 'group', 'partition')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for saved, expected in zip_longest(csv.DictReader(stream), chain(train, validation)):
            if not saved or not expected or any(saved.get(k) != expected[k] for k in fields):
                raise ValueError('Classifier development rows differ from the full approved split')
    info = _metadata(root, 'cohort.json')
    common.verify(Path(common.__file__).with_name('baseline.py'), info['baseline_code_sha256'])
    classes = {label: i for i, label in enumerate(sorted({row['label'] for row in train}))}
    if (len(classes) < 2 or info['classes'] != classes or info['supervised_train'] != len(train)
            or info['validation'] != len(validation)):
        raise ValueError('Classifier class map or split counts differ from the approved release')
    return classes


def _align(rows, approved):
    fields = ('id', 'sha256', 'group', 'partition', 'image_path')
    aligned = []
    for saved in rows:
        source = approved.pop(saved['id'], None)
        if not source or any(saved.get(k) != source[k] for k in fields):
            raise ValueError('Duplicate or mismatched restoration cohort identity')
        aligned.append({k: source[k] for k in (*fields, 'label')})
    return aligned


def load_inputs(queue: Path, classifier: Path) -> tuple[dict, list[dict], dict, int]:
    plan, _ = collect(queue)
    settings = plan['settings']
    for name in ('models.py', 'restore.py'):
        common.verify(Path(__file__).resolve().parents[1] / name, plan['code'][name])
    config = _metadata(classifier, 'configuration.json')
    status = _metadata(classifier, 'status.json')
    summary = _metadata(classifier, 'summary.json')
    if (status.get('status') != 'COMPLETED' or summary.get('status') != 'COMPLETED_DEVELOPMENT'
            or any(r.get('reserved_test_evaluated') is not False for r in (status, summary, config))):
        raise ValueError('Expected a completed development-only classifier')
    digest = settings['release_sha256']
    if (config['release_sha256'] != digest or summary['release_sha256'] != digest
            or config['size'] != settings['size'] or config['command'] != 'vision'
            or type(config['embedding_dim']) is not int or config['embedding_dim'] < 2):
        raise ValueError('Classifier and restoration inputs are incompatible')

    release = common.load_release(settings['manifest'], digest)
    train = [r for r in release if r['partition'] == 'train' and r['label']]
    validation = [r for r in release if r['partition'] == 'validation']
    classes = _check_classifier(classifier, summary, train, validation)
    cohort = _metadata(queue, 'cohort.json')
    _align(cohort['train'], {r['id']: r for r in release if r['partition'] == 'train'})
    rows = _align(cohort['validation'], {r['id']: r for r in validation})
    for row in rows:
        common.safe_image(settings['image_root'], row)
    return plan, rows, classes, config['embedding_dim']
