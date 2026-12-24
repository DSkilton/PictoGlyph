"""Evidence for PictoGlyph's development runners. Keep labels and source paths out of the receipts."""

from contextlib import contextmanager
from pathlib import Path

from .capture import capture, fingerprint
from .decision import _criteria
from .files import encode, read, sha256


_SETTINGS = ('epochs', 'batch_size', 'lr', 'metadata_dropout', 'late_weight', 'fixed_budget', 'attention',
             'ablation', 'steps', 'patience', 'lr_patience', 'min_delta', 'fusion_dimension', 'embedding_dimension',
             'reference', 'validation', 'device', 'metadata_present_reference', 'distinct_present_metadata_reference')


def _settings(source):
    return {key: source[key] for key in _SETTINGS if key in source}


def _runner_files(directory, seeds):
    names = ['summary.json']
    for seed in seeds:
        folder = directory / f'seed-{seed}'
        for pattern in ('*.json', '*.jsonl', '*/*.json', '*/*.jsonl', '*/*.pt', '*/*.npy', '*/*.npz'):
            names.extend(path.relative_to(directory).as_posix() for path in sorted(folder.glob(pattern)))
    return names


def _checkpoint(fixed):
    if fixed:
        return {'kind': 'fixed_final_epoch'}
    return {'kind': 'best_checkpoint', 'metric': 'mrr', 'direction': 'MAXIMISE', 'tie_break': 'first_epoch'}


def _scores(summary):
    return {arm: {metric: stats['mean'] for metric, stats in measures.items()}
            for arm, measures in summary['aggregate'].items()}


def _source(config, runner):
    code = config['implementation_sha256']
    return {'runner': code[runner], 'common': code['pg_research_common.py']}


@contextmanager
def observations(directory, criteria_path=None):
    config, _ = read(directory / 'configuration.json', 32 << 20)
    args, profile = config['arguments'], config['profile']
    seeds = args['seeds']
    inputs = {key: profile[key + '_sha256'] for key in ('observations', 'vectors', 'evidence')}
    inputs.update(relevance=config['relevance_sha256'], reviewed_index=fingerprint(directory / 'vector_index.json'))
    parameters = {**_settings(args), **_settings(config)}
    code = _source(config, 'pg_observation_learning.py')
    code.update(embeddings=config['implementation_sha256']['pg_observation_embeddings.py'],
                features=config['implementation_sha256']['pg_observation_features.py'])
    experiment = 'observation_learning'
    selection = _checkpoint(args['fixed_budget'])
    if args['baseline_only']:
        experiment, selection, seeds = 'observation_baseline', {'kind': 'none'}, []
    elif args['modality_fusion']:
        experiment, selection = 'observation_fusion', _checkpoint(True)
    if criteria_path is not None:
        if experiment != 'observation_learning' or profile.get('test_vectors_excluded') is not True:
            raise ValueError('Predeclared model criteria require standard development observations')
        criteria, inputs['criteria'] = read(criteria_path, 1 << 20)
        selection['criteria'] = _criteria(criteria)
    with capture(directory, experiment=experiment, seeds=seeds, inputs=inputs, parameters=parameters,
                 selection=selection, implementation=code, bound_files=['configuration.json', 'vector_index.json']) as record:
        elapsed = {}
        yield elapsed
        files = sorted(p.name for p in directory.glob('baseline*') if p.is_file())
        baseline, _ = read(directory / 'baseline.json')
        results = {'baseline': baseline}
        if experiment == 'observation_learning':
            summary, _ = read(directory / 'summary.json')
            if list(elapsed) != seeds or len(summary['per_seed']) != len(seeds):
                raise ValueError('Not all configured seeds produced results')
            results.update(mean_scores=_scores(summary), seed_wall_time_ms=list(elapsed.values()))
            files.extend(_runner_files(directory, seeds))
            for seed, expected in zip(seeds, summary['per_seed'], strict=True):
                measured, _ = read(directory / f'seed-{seed}' / 'comparison.json')
                if encode(measured) != encode(expected):
                    raise ValueError('Seed results differ from the final summary')
            if args['ablation']:
                changed = [read(directory / f'seed-{s}' / 'shuffle_audit.json')[0]['changed_observations'] for s in seeds]
                results.update(shuffle_changes=changed, ineffective_shuffle=0 in changed)
        elif experiment == 'observation_fusion':
            files.extend(['summary.json', 'modality_fusion/summary.json'])
        record.complete(results=results, files=files)


@contextmanager
def fusion(directory, labels, groups):
    config, _ = read(directory / 'configuration.json')
    seeds = config['seeds']
    inputs = {'vectors': fingerprint(directory / 'input_vectors.npz'), 'index': fingerprint(directory / 'vector_index.json'),
              'labels': sha256(encode(list(labels))), 'groups': sha256(encode(list(groups)))}
    with capture(directory, experiment='modality_fusion', seeds=seeds, inputs=inputs, parameters=_settings(config),
                 selection=_checkpoint(True), implementation={'runner': config['implementation_sha256']},
                 bound_files=['configuration.json', 'input_vectors.npz', 'vector_index.json']) as record:
        yield
        summary, _ = read(directory / 'summary.json')
        results = {'mean_scores': _scores(summary), 'single_metadata_signature': config['distinct_present_metadata_reference'] <= 1}
        if 'shuffled_context' in summary['aggregate']:
            changed = [read(directory / f'seed-{s}' / 'shuffled_context' / 'training.json')[0]['changed_context_rows'] for s in seeds]
            results.update(shuffle_changes=changed, ineffective_shuffle=0 in changed)
        record.complete(results=results, files=_runner_files(directory, seeds))


@contextmanager
def context_ablation(directory: Path, vectors_sha256):
    config, _ = read(directory / 'configuration.json', 32 << 20)
    args, data = config['arguments'], config['data']
    seeds = args['seeds']
    inputs = {key: data[key + '_sha256'] for key in ('manifest', 'split', 'spec') if key + '_sha256' in data}
    inputs.update(vectors=vectors_sha256)
    with capture(directory, experiment='context_ablation', seeds=seeds, inputs=inputs,
                 parameters={**_settings(args), **_settings(data)}, selection=_checkpoint(False),
                 implementation=_source(config, 'pg_context_ablation.py'), bound_files=['configuration.json', 'protocol.json']) as record:
        yield
        summary, _ = read(directory / 'summary.json')
        changes = [read(directory / f'seed-{s}' / 'shuffled_context' / 'result.json')[0] for s in seeds]
        fractions = [[row[f'shuffle_changed_{part}_fraction'] for part in ('reference', 'validation')] for row in changes]
        results = dict(mean_scores=_scores(summary), shuffle_fractions=fractions, ineffective_shuffle=any(0 in f for f in fractions))
        record.complete(results=results, files=_runner_files(directory, seeds))
