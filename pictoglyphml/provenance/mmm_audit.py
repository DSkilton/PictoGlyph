import csv
import hashlib
import io
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

from .files import digest


_COLUMNS = ['relative_path', 'document', 'expected_label', 'predicted_label', 'rank', 'supported']


class _Mismatch(ValueError):
    pass


def _check(condition, message):
    if not condition:
        raise _Mismatch(message)


def _same(value, expected):
    return type(value) in (int, float) and isclose(value, expected, rel_tol=0, abs_tol=1e-12)


def _outputs(summary):
    if 'results' in summary:
        rows = summary['results']
        _check(isinstance(rows, list) and len(rows) >= 2 and summary['selection_rule'].startswith(
            'Maximum validation Top-1; ties favour smaller alpha.'), 'Unrecognised sensitivity rule or grid.')
        weights = [row['alpha'] for row in rows]
        _check(all(type(a) in (int, float) and isfinite(a) and a >= 0 for a in weights)
               and len(set(weights)) == len(rows) and 0 in weights, 'Invalid sensitivity grid or missing baseline.')
        return {f'alpha_{i}': row for i, row in enumerate(rows)}, set()
    if 'models' in summary:
        models = summary['models']
        _check(summary['training_completed'] is True and set(models) == {'uniform', 'learned'},
               'Unexpected or unfinished mixture of experts run.')
        predictions = {name: models[name]['metrics'] for name in ('uniform', 'learned')}
        for name in ('rgb_expert', 'shape_expert', 'equal_gate_ablation'):
            predictions[name] = models['learned'][name + '_metrics']
        return predictions, {'gate_weights.csv', 'learned.pt', 'uniform.pt'}
    return {name: summary[name] for name in ('visual', 'contextual')}, {'style_log_lifts.json'}


def _verified_output(directory, name, expected, report):
    path = directory / name
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError
    raw = None
    with path.open('rb') as stream:
        if name.endswith('.csv'):
            raw = stream.read((32 << 20) + 1)
            _check(len(raw) <= 32 << 20, 'Prediction or gate file exceeds audit limits.')
            observed = hashlib.sha256(raw).hexdigest()
        else:
            observed = hashlib.file_digest(stream, 'sha256').hexdigest()
    _check(observed == digest(expected), 'A saved output differs from its recorded SHA-256.')
    report['evidence_sha256'][name] = observed
    return csv.reader(io.StringIO(raw.decode('utf-8-sig'), newline=''), strict=True) if raw is not None else None


def _scores(rows, metrics, summary, membership, report):
    _check(next(rows, None) == _COLUMNS, 'Unexpected prediction columns.')
    seen, ranks = {}, {}
    for row in rows:
        _check(len(row) == len(_COLUMNS) and all(row), 'Incomplete prediction row.')
        key, document, expected, predicted, text, support = row
        rank = int(text)
        _check(key not in seen and text == str(rank) and 0 <= rank <= summary['classes']
               and support == str(rank > 0) and (rank == 1) == (expected == predicted),
               'Duplicate query or inconsistent rank, support or prediction.')
        seen[key] = document, expected, support
        ranks[key] = rank
    _check(len(ranks) == summary['query_images'] and (not membership or seen == membership),
           'Query identities, labels, support or coverage differ between outputs.')
    if not membership:
        membership.update(seen)
    unsupported = sum(rank == 0 for rank in ranks.values())
    if 'all_queries' in metrics:
        _check(metrics['unsupported_queries'] == unsupported
               and metrics['supported_queries']['queries'] == len(ranks) - unsupported, 'Support counts disagree.')
        metrics = metrics['all_queries']
    values = {f'top_{k}': fmean(0 < rank <= k for rank in ranks.values()) for k in (1, 5, 10)}
    values['mrr'] = fmean(1 / rank if rank else 0 for rank in ranks.values())
    _check(metrics['queries'] == len(ranks) and all(_same(metrics[key], value) for key, value in values.items()),
           'Top-k or reciprocal rank differs from the saved predictions.')
    report['metrics_checked'] += len(values)
    report['prediction_rows_checked'] += len(ranks)
    report['unsupported_queries'] = unsupported
    return {key for key, rank in ranks.items() if rank == 1}


def _paired(baseline, adjusted, summary, count, sensitivity=False):
    overall = summary['paired']['overall']
    helped, harmed = len(adjusted - baseline), len(baseline - adjusted)
    _check(overall['queries'] == count and _same(overall['visual_top_1'], len(baseline) / count)
           and _same(overall['context_top_1'], len(adjusted) / count)
           and overall['helped'] == helped and overall['harmed'] == harmed,
           'Paired query changes differ from the saved predictions.')
    if sensitivity:
        _check(summary['helped'] == helped and summary['harmed'] == harmed, 'Sensitivity change counts disagree.')


def _gate(rows, membership):
    _check(next(rows, None) == ['relative_path', 'style', 'document_component', 'rgb_weight', 'shape_weight'],
           'Unexpected gate weight columns.')
    keys = set()
    for key, _, _, rgb, shape in rows:
        a, b = float(rgb), float(shape)
        _check(key not in keys and 0 <= a <= 1 and 0 <= b <= 1 and isclose(a + b, 1, abs_tol=1e-6),
               'Duplicate gate row or invalid weights.')
        keys.add(key)
    _check(keys == membership.keys(), 'Gate rows differ from prediction coverage.')


def _inspect(directory, summary, report):
    if directory.is_symlink():
        raise FileNotFoundError
    _check(summary['partition'] == 'validation' and summary['test_vectors_loaded'] is False
           and not (directory / 'evaluation_manifest.json').exists(), 'Expected validation-only predictions.')
    _check(type(summary['seed']) is int and all(type(summary[k]) is int and summary[k] > 0
                                              for k in ('query_images', 'reference_images', 'classes')),
           'Invalid seed or sample counts.')
    report['seeds'] = 1
    report['validation'] = summary['query_images']
    report['reference'] = summary['reference_images']
    if summary.get('trainingDataApproved') is not True or summary.get('databaseImportApproved') is not True:
        report['warnings'].append('Training and database import approval are not both established.')
    predictions, extras = _outputs(summary)
    names = {name + '_predictions.csv' for name in predictions} | extras
    hashes = summary['output_hashes']
    _check(set(hashes) == names, 'Unexpected or missing entries in the recorded output inventory.')
    membership, hits = {}, {}
    for name, metrics in predictions.items():
        filename = name + '_predictions.csv'
        rows = _verified_output(directory, filename, hashes[filename], report)
        hits[name] = _scores(rows, metrics, summary, membership, report)
    for name in sorted(extras):
        rows = _verified_output(directory, name, hashes[name], report)
        if name == 'gate_weights.csv':
            _gate(rows, membership)
    count = len(membership)
    if 'results' in summary:
        baseline = next(hits[name] for name, row in predictions.items() if row['alpha'] == 0)
        for name, row in predictions.items():
            _paired(baseline, hits[name], row, count, sensitivity=True)
        recorded = max(hits, key=lambda name: (len(hits[name]), -predictions[name]['alpha']))
        _check(_same(summary['selected_alpha'], predictions[recorded]['alpha'])
               and _same(summary['selected_validation_top_1'], len(hits[recorded]) / count),
               'Recorded alpha or score disagrees with the validation tie rule.')
        report.update(recorded_alpha=summary['selected_alpha'], recorded_validation_top_1=summary['selected_validation_top_1'])
        report['warnings'].append('The recorded alpha was tuned on validation data. Its score is exploratory.')
    elif 'visual' in predictions:
        _paired(hits['visual'], hits['contextual'], summary, count)
        report.update(helped=len(hits['contextual'] - hits['visual']), harmed=len(hits['visual'] - hits['contextual']))


def audit_mmm(directory: Path, summary: dict) -> dict:
    report = {'status': 'verified', 'seeds': 0, 'metrics_checked': 0, 'prediction_rows_checked': 0,
              'warnings': ['Original source bytes and model execution were not reverified.'],
              'issues': [], 'evidence_sha256': {}}
    try:
        _inspect(directory, summary, report)
    except (OSError, KeyError):
        report['status'] = 'incomplete'
        report['issues'].append('Required prediction evidence is missing or inaccessible.')
    except _Mismatch as error:
        report['status'] = 'mismatch'
        report['issues'].append(str(error))
    except (TypeError, ValueError, IndexError, AttributeError, csv.Error, OverflowError):
        report['status'] = 'mismatch'
        report['issues'].append('Malformed or inconsistent prediction evidence.')
    report['files_checked'] = len(report['evidence_sha256'])
    return report
