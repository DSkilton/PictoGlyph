"""P19–P26 development experiments. Separate CPU analysis and scheduled GPU work."""
import argparse
import fcntl
import json
import os
import platform
from pathlib import Path

from ..pg_extended_research.common import json_write, sha
from ..pg_integrated_research import design

HERE = Path(__file__).resolve().parent
SAMPLES = [17, 42, 73]
SEED, FRACTION = 17, .25


def _prior(folder):
    config, state = [json.loads((folder / name).read_text()) for name in ('run.json', 'summary.json')]
    if state.get('status') != 'FINISHED' or state.get('errors'):
        raise ValueError('Expected the completed P11–P18 run')
    for item in (config, state):
        if item.get('reserved_test_evaluated') is not False or (item['seed'], item['samples'], item['fraction']) != (SEED, SAMPLES, FRACTION):
            raise ValueError('Expected a development run with the original selected groups and full training arm')
    return state


def _check(reference, result):
    for part in ('train', 'validation'):
        if reference[part] != result[part]:
            raise ValueError('P18 groups changed')
    for old, new in [('P18','P19'), ('P18b','P22')]:
        if new not in result or result[new]['status'] != 'COMPLETE':
            continue
        a, b = reference[old], result[new]
        if a['status'] != 'COMPLETE' or a['validation_keys_sha256'] != b['validation_keys_sha256'] or a['n'] != b['n']:
            raise ValueError(f'Unmatched {old} validation queries')
        if new == 'P22' and any(abs(v-b['methods'][k]) > 1e-9 for k,v in a['methods'].items()):
            raise ValueError('Cue replay differs from P18b')
        if new == 'P19':
            for key, replay in [('sequence','sequence'), ('sequence_metadata','catalogue'), ('hidden_integrated','catalogue_graph')]:
                if abs(a['ablations'][key]['top1'] - b['ablations'][replay]['top1']) > 1e-12:
                    raise ValueError(f'P18 replay failed for {key}')


def _study(stage, name, train, val, snapshot, route_path, reference):
    from ..pg_contextual_research.comparisons import write_records
    from . import cues, history, letters, examples
    fields = ('group','split','ids','sequence_ids','editors','source')
    write_records(stage/'groups.jsonl', ({k:r[k] for k in fields if k in r} for r in train+val))
    result = dict(train=design.describe(train), validation=design.describe(val))
    result.update(letters.run(train, val, SEED, stage))
    if name == 'sicily-greek' and result['P26']['status'] == 'COMPLETE':
        result['P26']['examples'] = examples.select(stage)
    if name == 'sicily-greek':
        result.update(cues.run(train, val, snapshot, SEED, stage))
    if name != 'sicily-paired':
        result.update(history.run(train, val, snapshot, route_path, SEED, stage))
    if reference is not None:
        _check(reference, result)
    return result


def _text(args, state, prior):
    from ..pg_contextual_research import isicily
    from ..pg_contextual_research.__main__ import _source, _task
    from ..pg_integrated_research import routes
    from .report import write
    for source in args.sources:
        print('Verifying', source, flush=True)
        corpora, info = _source(source, args.research_root, args.cache, args.offline)
        if prior and prior['sources'][source] != json.loads(json.dumps(info)):
            raise ValueError(f'P18 source changed for {source}')
        state['sources'][source] = info
        route_path = None
        if source == 'sicily':
            route_path = routes.prefetch(args.cache, args.offline)
            state['sources']['orbis'] = dict(source=routes.SOURCE, checksums=routes.FILES, credit='Stanford ORBIS v2, modelled coastal links.')
        for name, rows in corpora.items():
            snapshot = args.cache / f'isicily-{isicily.REVISION}.zip' if name == 'sicily-greek' else None
            banks = {}
            for sample in SAMPLES:
                pair, val = design.arms(rows, sample, FRACTION)
                banks[f'selected-{sample}'] = pair['selected']
            banks['full'] = pair['full']
            runs = state['studies'][name] = {}
            for arm, train in banks.items():
                if (args.output/'PAUSE').exists():
                    return 'PAUSED'
                reference = prior['studies'][name][arm] if prior else None
                runs[arm] = _task(args.output, f'{name}-{arm}', lambda dst: _study(dst, name, train, val, snapshot, route_path, reference))
            write(args.output, state)
    return 'FINISHED'


def _device():
    import torch
    uuid = os.environ.get('GPUQ_GPU_UUID')
    if not os.environ.get('GPUQ_JOB_ID') or not uuid or os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
        raise RuntimeError('Submit P21 through gpuq with its GPU assignment')
    if torch.cuda.device_count() != 1 or (torch.tensor(6, device='cuda') * 7).item() != 42:
        raise RuntimeError('Worker CUDA check failed')
    props = torch.cuda.get_device_properties(0)
    actual = getattr(props, 'uuid', None)
    if actual is not None and str(actual).lower().removeprefix('gpu-') != uuid.lower().removeprefix('gpu-'):
        raise RuntimeError('Worker GPU UUID mismatch')
    print(f"CUDA check passed on {props.name} for job {os.environ['GPUQ_JOB_ID']}", flush=True)
    return dict(job=os.environ['GPUQ_JOB_ID'], uuid=uuid, name=props.name)


def _images(args, state, prior):
    import torch
    from ..pg_contextual_research.__main__ import _task
    from . import photographs
    torch.set_num_threads(1)
    state['sources']['hiragana'] = prior['sources']['hiragana']
    def build(stage):
        worker = _device() if args.device == 'cuda' else {}
        results = photographs.run(args.integrated, args.device, SEED, stage)
        for arm, entry in results.items():
            item = entry['P21']
            if sorted(item['by_shape']) != ['crack','edge','erosion','scratch','square'] or item['restoration_seeds'] != SAMPLES:
                raise ValueError('Expected all five shapes and three restoration seeds')
            if item['validation']['tokens'] != item['n'] or any(
                    item[k] != prior['studies']['hiragana'][arm][k] for k in ('train','validation')):
                raise ValueError('Expected the complete Hiragana validation cohort')
        if worker:
            worker['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        return dict(arms=results, worker=worker)
    result = _task(args.output, 'hiragana', build)
    state['worker'] = result['worker']
    state['studies']['hiragana'] = {arm:dict(train=d['P21']['train'], validation=d['P21']['validation'], **d)
                                    for arm,d in result['arms'].items()}
    return 'FINISHED'


def _settings(args):
    import numpy, scipy, sklearn
    files = [p for name in ('pg_evidence_fusion','pg_integrated_research','pg_contextual_research')
             for p in (HERE.parent/name).glob('*.py')] + [HERE.parent/'pg_extended_research/common.py']
    settings = dict(mode=args.mode, samples=SAMPLES, seed=SEED, fraction=FRACTION, reserved_test_evaluated=False,
                    code={str(p.relative_to(HERE.parent)):sha(p) for p in sorted(files)},
                    python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)
    if args.integrated:
        settings.update(integrated=str(args.integrated), prior={k:sha(args.integrated/k) for k in ('run.json','summary.json')})
    if args.mode == 'images':
        import torch
        settings.update(device=args.device, torch=str(torch.__version__))
    else:
        settings.update(cache=str(args.cache), research_root=str(args.research_root), sources=args.sources)
    return settings


def main(argv=None):
    os.umask(0o077)
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='mode', required=True)
    text = subs.add_parser('text')
    text.add_argument('--research-root', type=Path, default=Path('/srv/research/PictoGlyph/research'))
    text.add_argument('--cache', type=Path)
    text.add_argument('--sources', nargs='+', choices=('sicily','lire'), default=['sicily','lire'])
    text.add_argument('--offline', action='store_true')
    images = subs.add_parser('images')
    images.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    for sub in (text, images):
        sub.add_argument('--integrated', type=Path, required=sub is images)
        sub.add_argument('--output', type=Path, required=True)
        sub.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    out = args.output = args.output.resolve()
    protected = []
    if args.integrated:
        args.integrated = args.integrated.resolve()
        protected.append(args.integrated)
    if args.mode == 'text':
        if len(args.sources) != len(set(args.sources)):
            parser.error('Repeated input source')
        args.research_root = args.research_root.resolve()
        args.cache = (args.cache or args.research_root/'post-submission/contextual-cache').resolve()
        protected.extend([args.cache,args.research_root/'releases',args.research_root/'annotations'])
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in protected):
        parser.error('Keep outputs separate from inputs')
    prior = _prior(args.integrated) if args.integrated else None
    settings = _settings(args)
    from .report import write
    if args.resume and not (out/'run.json').is_file():
        parser.error('Resume requires run.json')
    out.mkdir(parents=True, exist_ok=args.resume)
    with (out/'.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            if json.loads((out/'run.json').read_text()) != settings:
                raise ValueError('Inputs, code or environment changed. Use a new output.')
        else:
            json_write(out/'run.json', settings)
        state = dict(status='RUNNING', mode=args.mode, sources={}, studies={}, reserved_test_evaluated=False)
        write(out, state)
        try:
            state['status'] = (_images if args.mode == 'images' else _text)(args,state,prior)
        except Exception as exc:
            state.update(status='FAILED', error=f'{type(exc).__name__}: {exc}')
            write(out,state)
            raise
        write(out, state)
        print(state['status'], out/'index.html', flush=True)


if __name__ == '__main__':
    main()
