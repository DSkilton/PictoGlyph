from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean

from .files import digest, linked, read


class _Mismatch(Exception):
    pass


def _require(condition, message='Inconsistent recognition evidence.'):
    if not condition:
        raise _Mismatch(message)


def _match(record, expected):
    for key, target in expected.items():
        value = record[key]
        if type(target) is float:
            valid = type(value) in (float, int) and isclose(value, target, rel_tol=0, abs_tol=1e-10)
        else:
            valid = type(value) is type(target) and value == target
        _require(valid, 'Recognition counts or scores disagree with the recorded evidence.')
    return len(expected)


def _load(directory, filename, result):
    path = directory / filename
    if linked(path):
        raise _Mismatch('Linked recognition files are excluded.')
    if not path.is_file():
        raise FileNotFoundError
    value, fingerprint = read(path)
    result.setdefault('evidence_sha256', {})[filename] = fingerprint
    result['files_checked'] += 1
    return value, fingerprint


def _check_groups(row, expected):
    totals = dict.fromkeys(('n', 'fixed', 'broken', 'top1', 'clean_top1', 'damaged_top1'), 0)
    groups = row['by_group']
    for group in groups.values():
        n, fixed, broken = group['n'], group['fixed'], group['broken']
        _require(all(type(x) is int and 0 <= x <= expected['n'] for x in (n, fixed, broken)) and n > 0)
        for key in ('n', 'fixed', 'broken'):
            totals[key] += group[key]
        for key in ('top1', 'clean_top1', 'damaged_top1'):
            _require(type(group[key]) in (float, int) and 0 <= group[key] <= 1)
            count = round(n * group[key])
            _require(0 <= count <= n)
            _match(group, {key: count / n})
            totals[key] += count
        hits = round(n * group['damaged_top1'])
        _require(broken <= hits and fixed <= n - hits)
        _match(group, {'top1': (hits + fixed - broken) / n, 'delta_pp': 100 * (fixed - broken) / n})
    for key in ('top1', 'clean_top1', 'damaged_top1'):
        totals[key] /= expected['n']
    _match(row, totals)
    return {key: (value['n'], value['clean_top1'], value['damaged_top1']) for key, value in groups.items()}


def _check_case(row, n, controls):
    pred = row['predictions']
    truth = pred['truth']
    for field in ('truth', 'clean', 'damaged', 'restored'):
        values = pred[field]
        minimum = -1 if field == 'truth' else 0
        _require(isinstance(values, list) and len(values) == n and all(type(x) is int and x >= minimum for x in values))
    clean, damaged, restored = ([a == b for a, b in zip(truth, pred[k])] for k in ('clean', 'damaged', 'restored'))
    fixed = sum(not a and b for a, b in zip(damaged, restored))
    broken = sum(a and not b for a, b in zip(damaged, restored))
    supported = sum(x >= 0 for x in truth)
    expected = dict(n=n, supported=supported, clean_top1=sum(clean) / n, damaged_top1=sum(damaged) / n,
                    top1=sum(restored) / n, fixed=fixed, broken=broken, delta_pp=100 * (fixed - broken) / n)
    checks = _match(row, expected)
    for prefix in ('clean_', 'damaged_', ''):
        score = row[prefix + 'top5']
        _require(type(score) in (float, int) and expected[prefix + 'top1'] <= score <= supported / n)
        _match(row, {prefix + 'top5': round(n * score) / n})
    groups = _check_groups(row, expected)
    replay = row['replay']
    _require(all(type(replay[k]) in (int, float) and 0 <= replay[k] <= 1 for k in ('masked_mae', 'saved_mae')))
    _require(all(type(replay[k]) is int for k in ('masked_pixels', 'target_ink_pixels')))
    _require(0 <= replay['target_ink_pixels'] <= replay['masked_pixels'] and replay['masked_pixels'] > 0)
    checks += _match(replay, {'mae_difference': replay['masked_mae'] - replay['saved_mae']})
    base = truth, pred['clean'], row['clean_top5'], {key: pair[:2] for key, pair in groups.items()}
    damage = pred['damaged'], row['damaged_top5'], groups, replay['masked_pixels'], replay['target_ink_pixels']
    _require(controls.setdefault('clean', base) == base and controls.setdefault(row['ratio'], damage) == damage,
             'Validation cohorts or damage controls differ between cases.')
    return checks


def _condition(row):
    model, train, steps, ratio = (row[k] for k in ('model', 'train_steps', 'steps', 'ratio'))
    _require(type(train) is int and type(steps) is int and ratio in (0.25, 0.4, 0.6))
    _require((model, train) in (('cnn', 1), ('grid', 8), ('nca', 8), ('nca', 16)))
    _require(steps in ({1} if model == 'cnn' else {4, train, 16}))
    return model, train, steps, ratio


def _check_summary(summary, cases):
    checks = 0
    seeds = set(next(iter(cases.values())))
    for row in summary['comparisons']:
        runs = cases.pop(_condition(row), {})
        _require(set(runs) == seeds, 'Missing or unmatched recognition conditions or seeds.')
        first = next(iter(runs.values()))
        expected = {k: first[k] for k in ('n', 'supported', 'clean_top1', 'clean_top5', 'damaged_top1', 'damaged_top5')}
        deltas = [r['delta_pp'] for r in runs.values()]
        expected.update(seeds=len(seeds), positive_seeds=sum(x > 0 for x in deltas),
                        min_delta_pp=min(deltas), max_delta_pp=max(deltas))
        for key in ('top1', 'top5', 'fixed', 'broken', 'delta_pp'):
            expected['mean_' + key] = fmean(r[key] for r in runs.values())
        checks += _match(row, expected)
    _require(not cases, 'Some recognition conditions are missing from the summary.')
    return len(seeds), checks


def _verify(directory, summary, run, progress, result):
    n = run['validation']
    _require(type(n) is int and n > 0 and (run['mask_seed'], run['update_seed']) == (8021, 91723))
    for field in ('classifier_sha256', 'classifier_summary', 'release_sha256', 'cohort_sha256', 'plan_sha256'):
        digest(run[field])
    _require(run['weights'] and run['code'] and set(run['weights']) == set(run['summaries']))
    for field in ('weights', 'summaries', 'code'):
        for value in run[field].values():
            digest(value)
    hashes = progress['results_sha256']
    count = len(hashes)
    _require(0 < count <= 9 * len(run['weights']))
    _match(progress, dict(total=count, completed=count))
    _match(summary, dict(evaluation_count=count))
    folder = directory / 'cases'
    _require(not linked(folder))
    expected = {f'{i:03d}.json' for i in range(1, count + 1)}
    _require(set(hashes) == expected, 'The progress ledger has missing or unexpected case names.')
    _require(not any(p.name not in expected for p in folder.glob('*.json')), 'Unexpected recognition case file.')
    controls, jobs, warnings = {}, {}, []
    cases = defaultdict(dict)
    for filename in sorted(expected):
        row, fingerprint = _load(folder, filename, result)
        _require(fingerprint == hashes[filename], 'A recognition case digest differs from the progress ledger.')
        condition, seed = _condition(row), row['seed']
        model, train, steps, ratio = condition
        name = f'{model}-steps{train}-s{seed}'
        _require(type(seed) is int and seed not in cases[condition] and name == row['name'] and name in run['weights'])
        jobs[name] = 3 if model == 'cnn' else 3 * len({4, train, 16})
        result['metrics_checked'] += _check_case(row, n, controls)
        if abs(row['replay']['mae_difference']) > 1e-5:
            warnings.append(f'{name} at {ratio:g}/steps{steps}')
        cases[condition][seed] = {k: v for k, v in row.items() if type(v) in (float, int)}
    _require(set(jobs) == set(run['weights']) and sum(jobs.values()) == count, 'Recognition job coverage is incomplete.')
    _require(warnings == summary['replay_mae_warnings'], 'Replay warnings differ from case measurements.')
    result['seeds'], checks = _check_summary(summary, cases)
    result.update(status='verified', cases=count, metrics_checked=result['metrics_checked'] + checks)
    if warnings:
        result['warnings'].append('Restoration error drift exceeds the recorded replay tolerance.')
    result['warnings'].append('Only saved top-1 predictions can be recomputed. Top-5 uses reported scores.')
    result['warnings'].append('The original split, checkpoints and source files were not independently verified.')


def audit_recognition(directory: Path, summary: dict) -> dict:
    result = dict(status='incomplete', seeds=0, metrics_checked=0, files_checked=0, issues=[], warnings=[])
    try:
        if summary.get('reserved_test_evaluated') is True:
            result.update(status='protected', issues=['Reserved evaluation declared.'])
            return result
        _require(not linked(directory))
        run, _ = _load(directory, 'run.json', result)
        if run.get('reserved_test_evaluated') is True:
            result.update(status='protected', issues=['Reserved evaluation declared.'])
            return result
        progress, _ = _load(directory, 'progress.json', result)
        if any(doc.get('reserved_test_evaluated') is not False for doc in (summary, run, progress)):
            result.update(status='protected', issues=['Development-only status is unconfirmed.'])
        elif progress.get('status') != 'COMPLETED' or summary.get('status') != 'COMPLETED_DEVELOPMENT':
            result['issues'].append('Recognition evaluation is unfinished.')
        else:
            _verify(directory, summary, run, progress, result)
    except (FileNotFoundError, KeyError, OSError):
        result['issues'].append('Required recognition evidence is unavailable.')
    except _Mismatch as exc:
        result.update(status='mismatch', issues=[str(exc)])
    except (TypeError, ValueError, AttributeError, ArithmeticError, RecursionError):
        result.update(status='mismatch', issues=['Malformed recognition evidence.'])
    return result
