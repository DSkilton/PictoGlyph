from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from math import isclose
from pathlib import Path
from statistics import fmean, stdev
from types import MappingProxyType

from .capture import verify_capture
from .files import digest, encode, linked, read, sha256


SCORES = ('top_1', 'top_5', 'top_10', 'macro_top_1', 'mrr')
COUNTS = ('queries', 'unsupported', 'top_score_tied_queries')
BASE_MODELS = {'learned_visual', 'learned_context_layout', 'learned_joint', 'learned_late'}
CONTROLS = {'learned_joint_layout_only', 'learned_joint_shuffled'}


@dataclass(frozen=True)
class Comparison:
    seed: int
    dataset: bytes
    result: bytes
    split_sha256: str
    code_sha256: str
    parameters: Mapping[str, str]
    metrics: Mapping[str, Mapping[str, float | int]]
    capture: Mapping | None = None


def _split(index, config):
    reference, validation = config['reference'], config['validation']
    if type(reference) is not int or type(validation) is not int or min(reference, validation) < 2:
        raise ValueError('Expected reference and validation populations')
    if not isinstance(index, list) or len(index) != reference + validation:
        raise ValueError('Split size differs from the run configuration')
    partitions = {'reference': set(), 'validation': set()}
    seen = set()
    revisions = set()
    members = []
    for position, row in enumerate(index):
        part = 'reference' if position < reference else 'validation'
        if row['partition'] != part:
            raise ValueError('Use only ordered reference and validation rows')
        key = row['observation_id']
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError('Repeated or invalid observation')
        seen.add(key)
        relevance = row['relevance']
        if relevance['observation_id'] != key or not all(isinstance(relevance[k], str) and relevance[k].strip()
                                                        for k in ('parallel_group', 'reviewer', 'evidence')):
            raise ValueError('Missing or mismatched review evidence')
        partitions[part].add(relevance['parallel_group'])
        revision = digest(row['revision_sha256'])
        if revision in revisions:
            raise ValueError('Repeated observation revision')
        revisions.add(revision)
        members.append([part, key, revision])
    if len(partitions['reference'] & partitions['validation']) < 2:
        raise ValueError('Need at least two shared relevance groups')
    unsupported = sum(row['relevance']['parallel_group'] not in partitions['reference'] for row in index[reference:])
    return sha256(encode(members)), unsupported


def _validate_scores(metrics, validation, unsupported):
    if set(metrics) != set(SCORES + COUNTS):
        raise ValueError('Unexpected comparison metrics')
    if any(type(metrics[k]) is not int or not 0 <= metrics[k] <= validation for k in COUNTS):
        raise ValueError('Invalid validation counts')
    if metrics['queries'] != validation or metrics['unsupported'] != unsupported:
        raise ValueError('Query counts do not match validation membership')
    for key in SCORES:
        value = metrics[key]
        if type(value) not in (int, float) or not 0 <= value <= 1 or Decimal(str(value)).as_tuple().exponent < -20:
            raise ValueError('Invalid or unrepresentable validation score')
    one, five, ten = (metrics[key] for key in ('top_1', 'top_5', 'top_10'))
    supported = (validation - unsupported) / validation
    if not one <= five <= ten <= supported:
        raise ValueError('Inconsistent top-k scores')
    if any(abs(score * validation - round(score * validation)) > 1e-8 for score in (one, five, ten)):
        raise ValueError('Top-k fractions disagree with validation size')
    lower = one + (five - one) / 5 + (ten - five) / 10
    upper = one + (five - one) / 2 + (ten - five) / 6 + (supported - ten) / 11
    if not lower - 1e-12 <= metrics['mrr'] <= upper + 1e-12:
        raise ValueError('Inconsistent reciprocal rank')


def _scores(directory, summary, expected, seeds, seed, validation, unsupported):
    if set(summary['aggregate']) != expected:
        raise ValueError('Unexpected aggregate model set')
    for current, recorded in zip(seeds, summary['per_seed'], strict=True):
        folder = directory / f'seed-{current}'
        if linked(folder):
            raise ValueError('Linked seed directory')
        values, fingerprint = read(folder / 'comparison.json')
        if not isinstance(values, dict) or set(values) != expected or encode(values) != encode(recorded):
            raise ValueError('Comparison differs from the configured seed or summary')
        for scores in values.values():
            _validate_scores(scores, validation, unsupported)
        if current == seed:
            selected = values, fingerprint
    for name in expected:
        for metric in SCORES:
            samples = [entry[name][metric] for entry in summary['per_seed']]
            aggregate = summary['aggregate'][name][metric]
            for field, value in [('mean', fmean(samples)), ('std', stdev(samples) if len(samples) > 1 else 0)]:
                if type(aggregate[field]) not in (int, float) or not isclose(aggregate[field], value, rel_tol=0, abs_tol=1e-12):
                    raise ValueError('Summary aggregate disagrees with seed comparisons')
    return selected


def _captured(directory, config, seed, split, summary):
    folder = directory / 'provenance'
    if 'provenance_schema' not in config and not folder.exists() and not linked(folder):
        return None
    start, finish = verify_capture(directory)
    seeds = config['arguments']['seeds']
    if (start['experiment'] != 'observation_learning' or finish['status'] != 'COMPLETED'
            or start['seeds'] != seeds or start['inputs']['reviewed_index'] != split
            or start['implementation']['runner'] != config['implementation_sha256']['pg_observation_learning.py']
            or not {'configuration.json', 'vector_index.json'} <= start['bound_files'].keys()
            or finish['artifacts'].get('summary.json') != summary):
        raise ValueError('Comparison is not bound to a completed observation run')
    times = finish['results']['seed_wall_time_ms']
    if len(times) != len(seeds) or any(type(n) is not int or n < 0 for n in times):
        raise ValueError('Invalid per-seed timing evidence')
    return MappingProxyType(dict(runId=f"{start['run_id']}-s{seed}", environmentSha256=start['environment_sha256'],
                                 wallTimeMillis=times[seeds.index(seed)], criteriaDefinedAt=start['started_at'],
                                 criteria=start['selection'].get('criteria'), finishedAt=finish['finished_at'],
                                 startSha256=finish['start_sha256'], outcomeSha256=finish['content_sha256']))


def _load(directory, seed):
    if (directory / 'evaluation_manifest.json').exists():
        raise ValueError('Held-out results cannot be used for selection')
    config, config_sha = read(directory / 'configuration.json', 32 << 20)
    summary, summary_sha = read(directory / 'summary.json')
    args = config['arguments']
    profile = config['profile']
    if summary['partition'] != 'validation' or profile.get('test_only') or profile.get('test_vectors_excluded') is not True:
        raise ValueError('Expected development validation evidence')
    if config.get('historical_metadata_available') is not True:
        raise ValueError('Missing historical metadata eligibility check')
    if args['baseline_only'] is not False or args.get('modality_fusion', False) is not False:
        raise ValueError('Expected a standard observation-learning development run')
    if any(type(args[k]) is not bool for k in ('attention', 'ablation')):
        raise ValueError('Unknown optional model settings')
    seeds = args['seeds']
    if not isinstance(seeds, list) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError('Invalid training seeds')
    if type(seed) is not int or seed not in seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Seed must occur once in this run')
    if not isinstance(summary['per_seed'], list) or len(seeds) != len(summary['per_seed']):
        raise ValueError('Incomplete per-seed summary')
    index, index_sha = read(directory / 'vector_index.json', 128 << 20)
    split, unsupported = _split(index, config)
    capture = _captured(directory, config, seed, index_sha, summary_sha)
    expected = set(BASE_MODELS)
    if args['attention']:
        expected.add('learned_joint_attention')
    if args['ablation']:
        expected.update(CONTROLS)
    metrics, comparison_sha = _scores(directory, summary, expected, seeds, seed, config['validation'], unsupported)
    implementation = digest(config['implementation_sha256']['pg_observation_learning.py'])
    dataset = encode({
        'schemaVersion': 1, 'kind': 'observation-development', 'reference': config['reference'],
        'validation': config['validation'], 'splitSha256': split, 'relevanceSha256': digest(config['relevance_sha256']),
        'observationsSha256': digest(profile['observations_sha256']), 'vectorsSha256': digest(profile['vectors_sha256']),
        'cropEvidenceSha256': digest(profile['evidence_sha256']), 'reviewedIndexSha256': index_sha
    })
    result_fields = {
        'schemaVersion': 1, 'kind': 'observation-comparison', 'seed': seed, 'datasetSha256': sha256(dataset),
        'configurationSha256': config_sha, 'comparisonSha256': comparison_sha, 'metrics': metrics
    }
    if capture is not None:
        result_fields.update(startSha256=capture['startSha256'], outcomeSha256=capture['outcomeSha256'])
    result = encode(result_fields)
    candidates = {name: MappingProxyType(metrics[name]) for name in sorted(expected - CONTROLS)}
    parameters = {name: sha256(encode({'model': name, 'seed': seed, 'configurationSha256': config_sha})) for name in candidates}
    return Comparison(seed, dataset, result, split, implementation, MappingProxyType(parameters), MappingProxyType(candidates), capture)


def load_comparison(directory: Path, seed: int) -> Comparison:
    try:
        return _load(directory, seed)
    except (AttributeError, KeyError, TypeError, IndexError, OSError, OverflowError, RecursionError):
        raise ValueError('Missing or malformed observation-learning evidence') from None
