"""PictoGlyph P11–P18. Compare fixed training subsets and all eligible training groups."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import traceback
from pathlib import Path

import matplotlib
import numpy as np
import PIL
import scipy
import sklearn

from ..pg_contextual_research import isicily
from ..pg_contextual_research.__main__ import _source, _task
from ..pg_extended_research.common import json_write, sha
from . import design, networks, reasoning, report, semantics, visual

SOURCES = ('sicily', 'lire', 'hiragana')
SHAPES = ('square', 'scratch', 'crack', 'erosion', 'edge')
HERE = Path(__file__).resolve().parent


def _settings(args):
    files = [*HERE.glob('*.py'), *(HERE.parent/'pg_contextual_research').glob('*.py'),
             HERE.parent/'pg_extended_research/common.py']
    prior = {}
    version = None
    if args.recognition:
        import torch
        version = str(torch.__version__)
        files.extend((HERE.parent/'pg_spatial_research').rglob('*.py'))
        files.append(HERE.parent/'pg_extended_research/baseline.py')
        prior = {p: sha(args.recognition/p) for p in ['run.json', 'progress.json', 'summary.json']}
    return dict(seed=args.seed, samples=args.samples, fraction=args.fraction, sources=args.sources, no_routes=args.no_routes,
                recognition=str(args.recognition.resolve()) if args.recognition else None, shapes=args.shapes,
                recognition_hashes=prior, research_root=str(args.research_root.resolve()),
                code={str(p.relative_to(HERE.parent)): sha(p) for p in sorted(files) if 'tests' not in p.parts},
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                pillow=PIL.__version__, matplotlib=matplotlib.__version__, torch=version,
                fonts={k: visual._font(k)[2] for k in visual.FAMILIES}, reserved_test_evaluated=False)


def _partitions(rows, args):
    banks = {}
    for sample in args.samples:
        pair, val = design.arms(rows, sample, args.fraction)
        banks[f'selected-{sample}'] = pair['selected']
    return dict(banks, full=pair['full']), val


def _study(stage, name, train, val, latin, seed, snapshot):
    from ..pg_contextual_research.comparisons import write_records
    write_records(stage/'groups.jsonl', ({k: r[k] for k in ('group', 'split', 'ids', 'editors', 'source') if k in r}
                                          for r in train+val))
    results = dict(train=design.describe(train), validation=design.describe(val))
    if name == 'sicily-greek':
        print('  P11 · Cross-script resemblance', flush=True)
        results['P11'] = visual.run(train, val, seed, latin)
        results['P11']['validation_keys_sha256'] = design.fingerprint([r['greek'] for r in results['P11'].get('candidates', [])])
    if name != 'sicily-paired':
        print('  P12–P14 · Geography, chronology and site links', flush=True)
        results.update(networks.run(train, val, seed, snapshot))
    if name == 'sicily-greek':
        print('  P15–P17 · Editorial categories, translation ranking and hidden cues', flush=True)
        results.update(semantics.run(train, val, seed, snapshot, include_bridge=True))
    if name != 'hiragana':
        print('  P18 · Hidden readings and synthetic visual ablations', flush=True)
        results['P18'] = reasoning.run(train, val, seed, stage)
    return results


def _run(args, out):
    settings = _settings(args)
    if args.resume:
        if settings != json.loads((out/'run.json').read_text()):
            raise ValueError('Changed data settings, model inputs, code or environment. Use a fresh output.')
    else:
        json_write(out/'run.json', settings)
    state = dict(status='RUNNING', fraction=args.fraction, samples=args.samples, seed=args.seed, sources={}, studies={},
                 errors={}, reserved_test_evaluated=False, image_evaluation_requested=bool(args.recognition))
    def error(name, exc):
        state['errors'][name] = f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
    def stop():
        state['status'] = 'PAUSED'
        report.write(out, state)
        print(f'Paused. Remove {out}/PAUSE and resume the same output.')
        return 0
    report.write(out, state)
    data = {}
    route_path = None
    for source in args.sources:
        if (out/'PAUSE').exists():
            return stop()
        try:
            print(f'Verifying {source}', flush=True)
            corpora, state['sources'][source] = _source(source, args.research_root, args.cache, args.offline)
            for name, rows in corpora.items():
                data[name] = _partitions(rows, args)
        except Exception as exc:
            error(source, exc)
    if 'sicily-greek' in data and not args.no_routes:
        from . import routes
        try:
            print('Verifying ORBIS transport data', flush=True)
            route_path = routes.prefetch(args.cache, args.offline)
        except Exception as exc:
            error('routes', exc)
    for name, (banks, val) in data.items():
        try:
            if name == 'sicily-greek' and 'lire' in args.sources and 'lire' not in data:
                raise ValueError('Required Greek–Latin comparison needs the specified LiRE input. Fix its error and resume.')
            snapshot = args.cache / f'isicily-{isicily.REVISION}.zip' if name == 'sicily-greek' else None
            runs = {}
            for arm, train in banks.items():
                if (out/'PAUSE').exists():
                    return stop()
                latin = data['lire'][0][arm] if 'lire' in data else None
                runs[arm] = _task(out, f'{name}-{arm}', lambda dst: _study(dst, name, train, val, latin, args.seed, snapshot))
                if name == 'sicily-greek' and route_path is not None:
                    def route_study(dst):
                        return dict(P14b=routes.run(train, val, args.seed, snapshot, route_path))
                    try:
                        result = _task(out, f'routes-{arm}', route_study)
                        runs[arm]['P14b'] = result['P14b']
                    except Exception as exc:
                        error(f'routes-{arm}', exc)
            if any('P14b' not in run for run in runs.values()):
                for run in runs.values():
                    run.pop('P14b', None)
            state['studies'][name] = runs
        except Exception as exc:
            error(name, exc)
        report.write(out, state)
    if args.recognition and 'hiragana' in data:
        from . import images
        try:
            if (out/'PAUSE').exists():
                return stop()
            banks, val = data['hiragana']
            cases = images.run(args.recognition, out, banks, val, args.seed, args.shapes, _task)
            for name, case in cases.items():
                state['studies'][name] = {k: dict(train=design.describe(banks[k]), validation=design.describe(val), P18=d)
                                          for k, d in case.items()}
        except images.Pause:
            return stop()
        except Exception as exc:
            error('photographs', exc)
    state['status'] = 'FINISHED_WITH_ERRORS' if state['errors'] else 'FINISHED'
    report.write(out, state)
    print(f"{state['status']} · {out/'index.html'}", flush=True)
    return int(bool(state['errors']))


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--research-root', type=Path, default=Path('/srv/research/PictoGlyph/research'))
    parser.add_argument('--sources', nargs='+', choices=SOURCES, default=list(SOURCES))
    parser.add_argument('--recognition', type=Path, help='Completed restoration-recognition folder. Enables full image evaluation.')
    parser.add_argument('--shapes', nargs='+', choices=SHAPES, default=list(SHAPES))
    parser.add_argument('--samples', nargs='+', type=int, default=[17, 42, 73], help='Seeds for selecting training groups')
    parser.add_argument('--fraction', type=float, default=.25)
    parser.add_argument('--seed', type=int, default=17, help='Shared control and visual degradation seed')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--no-routes', action='store_true', help='Skip the optional ORBIS sensitivity analysis')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.recognition and 'hiragana' not in args.sources:
        parser.error('Photographic evaluation requires the approved Hiragana source')
    if any(len(set(a)) != len(a) for a in (args.sources, args.samples, args.shapes)):
        parser.error('Duplicate sources, seeds or shapes')
    if not 0 < args.fraction < 1 or not all(0 <= i < 2**32 for i in [args.seed, *args.samples]):
        parser.error('Use a fraction in (0,1) and unsigned 32-bit seeds')
    if not args.cache:
        args.cache = args.research_root/'post-submission/contextual-cache'
    out = args.output.resolve()
    protected = [args.cache, args.research_root/'releases', args.research_root/'annotations']
    if args.recognition:
        protected.append(args.recognition)
    if any(out.is_relative_to(p.resolve()) or p.resolve().is_relative_to(out) for p in protected):
        parser.error('Use an output separate from inputs and the archive cache')
    if args.resume and not (out/'run.json').is_file():
        parser.error('No existing integrated run at that path')
    out.mkdir(parents=True, exist_ok=args.resume)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(args, out)


if __name__ == '__main__':
    raise SystemExit(main())
