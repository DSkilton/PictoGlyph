import hashlib
import json
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, stdev

from .files import _object, digest, encode, linked, read
from .observations import SCORES, _validate_scores


_MODELS = {'image_only', 'context_only', 'direct_concat', 'learned_fusion',
           'gated_fusion', 'aligned_fusion', 'shuffled_context'}


class _Mismatch(ValueError):
    pass


def _check(condition, message):
    if not condition:
        raise _Mismatch(message)


def _same(actual, expected):
    return type(actual) in (int, float) and isclose(actual, expected, rel_tol=0, abs_tol=1e-12)


def _split(index, config, summary, report):
    n, size = config['reference'], config['validation']
    _check(summary['partition'] == 'development_validation' and type(n) is int and type(size) is int
           and n > 0 and size > 0 and n == summary['reference'] and size == summary['validation']
           and n + size == len(index), 'Development split counts or partition differ.')
    flags = {}
    ids = {}
    for i, row in enumerate(index):
        part = 'reference' if i < n else 'validation'
        _check(row['partition'] == part and row['id'] not in ids, 'Invalid split order or duplicate target.')
        ids[row['id']] = part
        keys = [row.get('group', row.get('artefact_id')), digest(row['revision_sha256']), row.get('observation_id', row['id'])]
        for kind, key in enumerate(keys):
            _check(key and flags.setdefault((kind, key), part) == part, 'Missing group or cross-partition evidence.')
    unresolved = 0
    for row in index:
        for neighbour in row.get('context_ids', []):
            _check(neighbour != row['id'] and ids.get(neighbour, row['partition']) == row['partition'],
                   'A context link is self-referential or crosses partitions.')
            unresolved += neighbour not in ids
    if unresolved:
        report['warnings'].append(f'{unresolved} context links have no target row, so their split cannot be confirmed here.')
    classes = sorted({row['label'] for row in index[:n]})
    _check(classes == config['classes'] and len(classes) >= 2, 'Reference classes differ from configuration.')
    labels = set(classes)
    report.update(reference=n, validation=size, unsupported_queries=sum(row['label'] not in labels for row in index[n:]),
                  unresolved_context_links=unresolved)
    return index[n:], labels


def _rankings(path, targets, classes, expected, report):
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError
    fingerprint = hashlib.sha256()
    ranks, ties, groups = [], 0, defaultdict(list)
    with path.open('rb') as stream:
        for target in targets:
            line = stream.readline(1 << 20)
            _check(line and len(line) < 1 << 20, 'Missing or oversized ranking row.')
            fingerprint.update(line)
            row = json.loads(line.decode('utf-8'), object_pairs_hook=_object)
            label, rank = row['label'], row['first_rank']
            _check(row['id'] == target['id'] and label == target['label'], 'Ranking query differs from the index.')
            candidates = row['candidates']
            names = [item['label'] for item in candidates]
            scores = [item['score'] for item in candidates]
            _check(len(names) == len(set(names)) == min(10, len(classes)) and set(names) <= classes
                   and all(type(v) in (float, int) and isfinite(v) for v in scores)
                   and scores == sorted(scores, reverse=True), 'Malformed or unsorted ranked candidates.')
            if label in classes:
                _check(type(rank) is int and 1 <= rank <= len(classes), 'Invalid supported rank.')
                _check((names.index(label) + 1 == rank) if label in names else rank > len(names),
                       'First rank disagrees with displayed candidates.')
            else:
                _check(rank is None, 'Unsupported label has a rank.')
            ranks.append(rank)
            groups[label].append(rank == 1)
            ties += scores[0] - scores[1] <= 1e-7
        _check(not stream.read(1), 'Unexpected extra ranking query.')
    actual = {f'top_{k}': fmean(rank is not None and rank <= k for rank in ranks) for k in (1, 5, 10)}
    actual.update(mrr=fmean(1 / rank if rank else 0 for rank in ranks),
                  macro_top_1=fmean(fmean(hits) for hits in groups.values()))
    _check(ties == expected['top_score_tied_queries'] and all(_same(expected[k], v) for k, v in actual.items()),
           'Recomputed ranking metrics differ from the comparison.')
    report['ranking_files_checked'] += 1
    report['ranking_queries_checked'] += len(targets)
    return fingerprint.hexdigest()


def _aggregate(rows, aggregate, models, report):
    _check(set(aggregate) == models, 'Unexpected aggregate model set.')
    for name in models:
        for metric in SCORES:
            values = [row[name][metric] for row in rows]
            stats = aggregate[name][metric]
            _check(_same(stats['mean'], fmean(values)) and _same(stats['std'], stdev(values) if len(values) > 1 else 0),
                   'Reported mean or sample deviation differs from the seed values.')
            report['metrics_checked'] += 1


def _parent(directory, summary, config, load, report):
    parent = directory.parent
    if directory.name not in ('fusion_metadata', 'fusion_surrounding'):
        report['warnings'].append('No recognised parent experiment for source verification.')
        return
    prefix = directory.name.removeprefix('fusion_')
    source = load(parent / 'summary.json', 'parent_summary')
    preparation = load(parent / 'preparation.json', 'preparation')
    provenance = load(parent / 'fusion_provenance.json', 'fusion_provenance')
    report['provisional'] = source.get('status') == 'PROVISIONAL_DEVELOPMENT_ONLY'
    report['negative_declarations'] = [key for key in ('training_approved', 'historical_context_validated') if source.get(key) is False]
    _check(encode(source['modality_fusion'][prefix]) == encode(summary), 'Parent and child summaries disagree.')
    _check(encode({k: v for k, v in source.items() if k != 'modality_fusion'}) == encode(preparation),
           'Parent preparation evidence differs from the summary.')
    _check(provenance['parent_source_hashes'] == source['source_hashes']
           and provenance['learning_implementation_sha256'] == config['implementation_sha256']
           and provenance['data_status'] == source['status'] and source['parameters']['seeds'] == config['seeds']
           and source['eligible_targets'] == config['reference'] + config['validation'],
           'Parent provenance declarations disagree.')
    _check((config['neighbour_dimension'] > 0) == (prefix == 'surrounding'), 'Unexpected visual context setting.')
    if source.get('training_approved') is not True or source.get('historical_context_validated') is not True:
        report['warnings'].append('Training approval and historical context validation are not both established.')


def _inspect(directory, summary, report):
    files = report['evidence_sha256']

    def load(path, role):
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError
        value, files[role] = read(path, 128 << 20 if role == 'vector_index' else 8 << 20)
        return value

    if directory.is_symlink() or (directory / 'evaluation_manifest.json').exists():
        raise _Mismatch('Expected a local development experiment.')
    config = load(directory / 'configuration.json', 'configuration')
    digest(config['implementation_sha256'])
    seeds = config['seeds']
    _check(isinstance(seeds, list) and seeds and all(type(s) is int and 0 <= s < 2**32 for s in seeds)
           and len(set(seeds)) == len(seeds) == len(summary['per_seed']) == len(summary['classifier_per_seed']),
           'Missing, duplicate or inconsistent seeds.')
    report['seeds'] = len(seeds)
    targets, classes = _split(load(directory / 'vector_index.json', 'vector_index'), config, summary, report)
    _parent(directory, summary, config, load, report)
    skipped = set(summary['skipped'])
    _check(skipped <= _MODELS - {'image_only'} and config['alignment_eligible'] is ('aligned_fusion' not in skipped),
           'Model exclusions disagree with eligibility.')
    classifier = _MODELS - skipped
    cosine = classifier | ({'late_fusion'} if 'context_only' in classifier else set())
    if config['distinct_present_metadata_reference'] <= 1:
        report['warnings'].append('At most one distinct metadata signature was observed in the reference set.')
    report['metadata_signatures'] = config['distinct_present_metadata_reference']
    report['context_tied_queries'] = []
    changes = []
    for position, seed in enumerate(seeds):
        folder = directory / f'seed-{seed}'
        if linked(folder):
            raise FileNotFoundError
        key = f'seed_{position + 1}'
        comparison = load(folder / 'comparison.json', key + '_comparison')
        for family, models, rows in (('cosine', cosine, 'per_seed'), ('classifier', classifier, 'classifier_per_seed')):
            scores = comparison[family]
            _check(set(scores) == models and encode(scores) == encode(summary[rows][position]),
                   'Seed comparison differs from its summary or expected model set.')
            for model, metrics in sorted(scores.items()):
                _validate_scores(metrics, len(targets), report['unsupported_queries'])
                report['score_rows'] += 1
                if family == 'cosine':
                    if model == 'context_only':
                        report['context_tied_queries'].append(metrics['top_score_tied_queries'])
                    if linked(folder / model):
                        raise FileNotFoundError
                    path = folder / 'late_fusion_rankings.jsonl' if model == 'late_fusion' else folder / model / 'rankings.jsonl'
                    files[key + '_' + model + '_rankings'] = _rankings(path, targets, classes, metrics, report)
        if 'shuffled_context' in cosine:
            control = load(folder / 'shuffled_context' / 'training.json', key + '_shuffle')
            changed = control['changed_context_rows']
            _check(type(changed) is int and 0 <= changed <= report['reference'] + report['validation'], 'Invalid shuffle count.')
            changes.append(changed)
    if changes and min(changes) == 0:
        report['warnings'].append(f'Shuffling changed no context rows in {changes.count(0)} of {len(changes)} seeds.')
    report['changed_context_rows'] = changes
    _aggregate(summary['per_seed'], summary['aggregate'], cosine, report)
    _aggregate(summary['classifier_per_seed'], summary['classifier_aggregate'], classifier, report)


def audit_fusion(directory: Path, summary: dict) -> dict:
    report = {'status': 'verified', 'seeds': 0, 'metrics_checked': 0, 'score_rows': 0, 'ranking_files_checked': 0,
              'ranking_queries_checked': 0, 'warnings': ['Classifier scores have no independent per-query rankings.'],
              'issues': [], 'evidence_sha256': {}}
    try:
        _inspect(directory, summary, report)
    except (OSError, KeyError):
        report['status'] = 'incomplete'
        report['issues'].append('Required fusion evidence is missing or inaccessible.')
    except _Mismatch as error:
        report['status'] = 'mismatch'
        report['issues'].append(str(error))
    except (TypeError, ValueError, IndexError, AttributeError, RecursionError, OverflowError):
        report['status'] = 'mismatch'
        report['issues'].append('Malformed or inconsistent fusion evidence.')
    report['files_checked'] = len(report['evidence_sha256'])
    return report
