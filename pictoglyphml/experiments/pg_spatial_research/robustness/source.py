"""Verify the original paired measurements and the frozen assets before replay."""
import json
from pathlib import Path

import numpy as np

from ...pg_extended_research.common import sha, verify
from ..recognition.__main__ import _cases, _identity, _read
from ..recognition.inputs import load_inputs
from ..recognition.metrics import measure


def _prior(root, plan, rows, classes):
    status = _read(root / 'progress.json')
    summary = _read(root / 'summary.json')
    expected = list(_cases(plan))
    n = len(expected)
    if (status['status'] != 'COMPLETED' or summary['status'] != 'COMPLETED_DEVELOPMENT'
            or any(x.get('reserved_test_evaluated') is not False for x in (status, summary))
            or (status['completed'], status['total'], summary['evaluation_count']) != (n, n, n)
            or len(status['results_sha256']) != n or (root / 'cases').is_symlink()):
        raise ValueError('Expected a complete, development-only recognition run')
    truth = [classes.get(row['label'], -1) for row in rows]
    groups = [row['group'] for row in rows]
    runs, anchors = [], {}
    controls = {}
    for index, case in enumerate(expected, 1):
        key = f'{index:03d}.json'
        path = root / 'cases' / key
        verify(path, status['results_sha256'][key])
        row = _read(path)
        pred = row['predictions']
        if pred['truth'] != truth or any(row[k] != v for k, v in case.items()):
            raise ValueError(f'Unexpected original recognition case or labels at {key}')
        if (controls.setdefault('clean', pred['clean']) != pred['clean'] or
                controls.setdefault(case['ratio'], pred['damaged']) != pred['damaged']):
            raise ValueError('Inconsistent original controls')
        ranked = [np.asarray(pred[k])[:, None] for k in ('clean', 'damaged', 'restored')]
        scores = measure(truth, groups, *ranked)
        if scores['by_group'] != row['by_group'] or any(scores[k] != row[k] for k in ('n', 'fixed', 'broken', 'top1')):
            raise ValueError(f'Original predictions and manuscript scores disagree at {key}')
        runs.append(dict(**case, n=row['n'], by_group=row['by_group']))
        if case['model'] != 'nca' or case['steps'] == 16:
            anchors[case['name'], case['ratio'], case['steps']] = pred
    warnings = []
    if summary['replay_mae_warnings']:
        warnings.append(f"Prior report flagged {len(summary['replay_mae_warnings'])} restoration MAE differences.")
    return runs, anchors, warnings


def prepare(root, release_sha):
    saved = _read(root / 'run.json')
    if saved['release_sha256'] != release_sha or saved['device'] not in ('cpu', 'cuda'):
        raise ValueError('Unexpected release checksum or device')
    queue, classifier = Path(saved['queue']), Path(saved['classifier'])
    verify(queue / 'plan.json', saved['plan_sha256'])
    inputs = load_inputs(queue, classifier)
    plan, rows, classes, _ = inputs
    run = _identity(queue, classifier, plan, saved['device'])
    if json.loads(json.dumps(run, default=str)) != saved:
        raise ValueError('Recognition code, settings, cohort, library version or checkpoint changed')
    previous, anchors, warnings = _prior(root, plan, rows, classes)
    return inputs, run, previous, anchors, warnings


def fingerprint(root, context, jobs):
    source = {name: sha(root / name) for name in ('run.json', 'progress.json', 'summary.json')}
    code = {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')}
    return dict(recognition=str(root), recognition_hashes=source, code=code, jobs=jobs,
                context_runs=str(context) if context else None, reserved_test_evaluated=False)
