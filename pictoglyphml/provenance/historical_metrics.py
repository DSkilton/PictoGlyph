from collections import defaultdict
from math import isclose, isfinite
from statistics import fmean, pstdev, stdev

from .files import read
from .observations import SCORES


def _number(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError('Expected a finite number')
    return value


def _compare(samples, recorded, deviation='std', population=False):
    numbers = [_number(x) for x in samples]
    if not isclose(_number(recorded['mean']), fmean(numbers), abs_tol=1e-12, rel_tol=1e-12):
        raise ValueError('Reported mean differs from seed scores')
    if len(numbers) == 1 and recorded[deviation] is None:
        return
    spread = pstdev(numbers) if population or len(numbers) == 1 else stdev(numbers)
    if not isclose(_number(recorded[deviation]), spread, abs_tol=1e-12, rel_tol=1e-12):
        raise ValueError('Reported spread differs from seed scores')


def _walk(samples, aggregate, deviation='std', population=False):
    if not isinstance(aggregate, dict) or not aggregate or not all(isinstance(s, dict) for s in samples):
        raise ValueError('Incomplete model or cohort')
    if set(SCORES).intersection(aggregate):
        if set(aggregate) != set(SCORES):
            raise ValueError('Missing retrieval measure')
        for sample in samples:
            if not all(0 <= _number(sample[key]) <= 1 for key in SCORES):
                raise ValueError('Out-of-range score')
            if not sample['top_1'] <= sample['top_5'] <= sample['top_10']:
                raise ValueError('Inconsistent top-k counts')
        for key in SCORES:
            _compare([s[key] for s in samples], aggregate[key], deviation, population)
        return len(SCORES)
    metadata = {'classes_with_requested_support', 'support_histogram', 'prototype_count'}
    if any(set(s) - metadata != set(aggregate) for s in samples):
        raise ValueError('Inconsistent model or cohort coverage')
    return sum(_walk([s[k] for s in samples], child, deviation, population) for k, child in aggregate.items())


def _relationship(rows, aggregate, seeds):
    by_arm = defaultdict(dict)
    for row in rows:
        arm, seed = row['arm'], row['seed']
        if type(seed) is not int or seed in by_arm[arm]:
            raise ValueError('Duplicate seed or invalid seed')
        by_arm[arm][seed] = row
    if not aggregate or set(by_arm) != set(aggregate):
        raise ValueError('Missing relationship model')
    checked = 0
    for arm, metrics in aggregate.items():
        if set(by_arm[arm]) != set(seeds) or not all('retrieval.' + key in metrics for key in SCORES):
            raise ValueError('Incomplete relationship comparison')
        for key, stats in metrics.items():
            section, field = key.split('.', 1)
            samples = [r[section][field] for r in by_arm[arm].values()]
            _compare(samples, stats, 'sd')
            checked += 1
    return checked


def _check_seeds(seeds, rows):
    if not isinstance(seeds, list) or not seeds or not all(type(s) is int for s in seeds):
        raise ValueError('Missing seed identifiers')
    if len(set(seeds)) != len(seeds) or not isinstance(rows, list) or not rows:
        raise ValueError('Duplicate seed or missing records')


def audit_legacy(directory, summary):
    files = {}
    if isinstance(summary.get('experiment'), dict) and 'runs' in summary['experiment']:
        records = summary['experiment']
        seeds = summary['parameters']['seeds']
        rows = records['runs']
        _check_seeds(seeds, rows)
        if [r['seed'] for r in rows] != seeds:
            raise ValueError('Pilot seed order differs')
        checked = _walk([{k: v for k, v in row.items() if k != 'seed'} for row in rows], records['aggregate'])
    else:
        if not (directory / 'configuration.json').is_file():
            raise FileNotFoundError
        config, files['configuration.json'] = read(directory / 'configuration.json')
        seeds = config.get('seeds', config.get('arguments', {}).get('seeds'))
        if 'per_seed' not in summary:
            if config.get('evaluation') != 'validation only':
                raise ValueError('Unknown pilot scope')
            if not (directory / 'results.json').is_file():
                raise FileNotFoundError
            results, files['results.json'] = read(directory / 'results.json')
            if set(results) != {str(s) for s in seeds}:
                raise ValueError('Missing pilot comparison')
            rows = list(results.values())
            _check_seeds(seeds, rows)
            checked = _walk(rows, summary, 'sd', population=True)
        else:
            rows = summary['per_seed']
            _check_seeds(seeds, rows)
            if summary.get('seeds', seeds) != seeds:
                raise ValueError('Configuration differs from seeds')
            if 'arm' in rows[0]:
                checked = _relationship(rows, summary['aggregate'], seeds)
            else:
                if len(rows) != len(seeds):
                    raise ValueError('Seed count differs')
                checked = _walk(rows, summary['aggregate'])
    return {'status': 'verified', 'seeds': len(seeds), 'metrics_checked': checked,
            'files_checked': len(files), 'evidence_sha256': files, 'issues': [],
            'warnings': ['Summary arithmetic only. Original weights, split separation and selection intent are unverified.']}
