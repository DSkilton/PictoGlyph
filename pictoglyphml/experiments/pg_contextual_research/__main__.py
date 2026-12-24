"""CPU-only contextual research on versioned editorial data."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import tempfile
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
import sklearn

from ..pg_extended_research.common import json_write, sha
from . import comparisons, conditioning, graph, hiragana, isicily, lire, readings, report, sequence


SOURCES = ('sicily', 'lire', 'hiragana')
HERE = Path(__file__).resolve().parent


def catalogue(rows, output):
    train, val = comparisons.split(rows)
    if not train or not val or not all(r['source'] and r['group'] and r['tokens'] for r in rows):
        raise ValueError('Missing group identity, provenance, signs or development partition')
    if any(r['ordered'] and sum(map(len, r['sequences'])) != len(r['tokens']) for r in rows):
        raise ValueError('Lost sequence boundaries')
    def metadata(r):
        return {k: v for k, v in r.items() if k not in {'tokens', 'sequences', 'paired', 'expansions', 'sequence_ids'}} | {
            'sign_counts': dict(Counter(r['tokens'])), 'sequence_ids': sorted(set(r.get('sequence_ids', [])))}

    comparisons.write_records(output / 'catalogue.jsonl', (metadata(r) for r in rows))
    coverage = {}
    for side, records in (('train', train), ('validation', val)):
        coverage[side] = dict(groups=len(records), tokens=sum(len(r['tokens']) for r in records),
                              dated=sum(r['date_min'] is not None for r in records),
                              placed=sum(bool(r['region']) for r in records), material=sum(bool(r['material']) for r in records),
                              ordered=sum(r['ordered'] for r in records), languages=sorted({r.get('language', '') for r in records if r.get('language')}))
    return dict(status='COMPLETE', coverage=coverage, scripts=sorted({r['script'] for r in rows}),
                date_basis=sorted({r['date_basis'] for r in rows if r['date_basis']}),
                place_basis=sorted({r['region_basis'] for r in rows if r.get('region_basis') and r['region']}))


def _study(rows, output, seed, paired=False):
    results = dict(P5=catalogue(rows, output))
    if paired:
        results['P9'] = comparisons.correspondence(rows, output, seed)
        return results
    print('  P6–P7  Learning the sign graph and predicting catalogue metadata', flush=True)
    results.update(graph.run(rows, output, seed))
    if any(row['ordered'] for row in rows):
        print('  P8/P10  Testing neighbours and ranked readings', flush=True)
        results.update(sequence.run(rows, output, seed))
        results['P8']['metadata'] = conditioning.evaluate(rows, seed)
    else:
        reason = 'Isolated publisher variants have no verified sequence order. Only graph and temporal studies apply.'
        results.update(P8=dict(status='NOT_APPLICABLE', reason=reason), P10=dict(status='NOT_APPLICABLE', reason=reason))
    if any(r.get('expansions') for r in rows):
        results['P10']['expansions'] = readings.evaluate(rows, output, seed)
    print('  P9  Comparing early and late sign use', flush=True)
    results['P9'] = comparisons.temporal(rows, output, seed)
    return {key: results[key] for key in ('P5', 'P6', 'P7', 'P8', 'P9', 'P10')}


def _source(name, root, cache, offline):
    if name == 'hiragana':
        manifest = root / 'releases/hiragana-v1-approved/manifest.csv'
        context = root / 'annotations/hiragana-context/context-approved.csv'
        return {name: hiragana.load(manifest, context)}, dict(release_sha256=hiragana.RELEASE_SHA,
                context_sha256=hiragana.CONTEXT_SHA, credit='Zeng, Chau & Atkins, Jibo-labelled classical hiragana. NIJL et al., processed by CODH. CC BY-SA 4.0.',
                source=hiragana.SOURCE, manuscript_source='https://doi.org/10.20676/00000340')
    if name == 'lire':
        path = root / 'releases/lire-pilot-v1-approved/sequences.jsonl'
        return {name: lire.load(path)}, dict(release_sha256=lire.RELEASE_SHA, approval_sha256=lire.APPROVAL_SHA,
                review_sha256=sha(path.with_name('review.json')), source=lire.SOURCE,
                credit='LiRE, approved local pilot. Normalised editorial Latin transcription only.')
    path = cache / f'isicily-{isicily.REVISION}.zip'
    if not offline and not path.exists():
        print('  Fetching the public I.Sicily snapshot (about 24 MiB)', flush=True)
        isicily.fetch(path)
    return isicily.load(path)


def _task(output, name, build):
    folder = output / name
    if folder.exists():
        saved = json.loads((folder / 'results.json').read_text(encoding='utf8'))
        if saved.get('reserved_test_evaluated') is not False:
            raise ValueError('Unexpected results scope')
        if (output / (name + '.sha256')).read_text().strip() != sha(folder / 'results.json'):
            raise ValueError('Results checksum mismatch')
        for path, digest in saved['checksums'].items():
            if Path(path).name != path or sha(folder / path) != digest:
                raise ValueError('Previously completed file changed')
        print(f'{name} · verified completed results', flush=True)
        return saved
    print(f'{name} · starting', flush=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        results = build(stage)
        results['checksums'] = {p.name: sha(p) for p in sorted(stage.iterdir())}
        results['reserved_test_evaluated'] = False
        json_write(stage / 'results.json', results)
        (output / (name + '.sha256')).write_text(sha(stage / 'results.json') + '\n')
        stage.rename(folder)
    print(f'{name} · ' + ', '.join(k + ' ' + v['status'] for k, v in results.items() if k.startswith('P')), flush=True)
    return results


def run(args):
    output = args.output.resolve()
    if output.exists() and not args.resume:
        raise FileExistsError(f'Use --resume to verify and continue {output} or choose a new output')
    if args.resume and not (output / 'run.json').is_file():
        raise ValueError('Resume requires an existing contextual run')
    if args.cache.resolve().is_relative_to(output):
        raise ValueError('Use a separate archive cache outside the results')
    output.mkdir(parents=True, exist_ok=args.resume)
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = dict(seed=args.seed, sources=args.sources, research_root=str(args.research_root.resolve()),
                        code={p.name: sha(p) for p in [*sorted(HERE.glob('*.py')), HERE.parent / 'pg_extended_research/common.py']},
                        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                        reserved_test_evaluated=False, scope='Private development only. No release, approval, production or database changes.')
        if args.resume:
            if settings != json.loads((output / 'run.json').read_text()):
                raise ValueError('Code, environment, root, source list or seed changed. Use a fresh output.')
        else:
            json_write(output / 'run.json', settings)
        state = dict(runs={}, sources={}, errors={}, status='RUNNING', reserved_test_evaluated=False, seed=args.seed)
        report.write(output, state)
        data = {}
        for name in args.sources:
            print(f'P5 · Checking {name}', flush=True)
            try:
                corpora, metadata = _source(name, args.research_root, args.cache, args.offline)
                state['sources'][name] = metadata
                for corpus, rows in corpora.items():
                    state['runs'][corpus] = _task(output, corpus, lambda dst: _study(rows, dst, args.seed, corpus == 'sicily-paired'))
                    data[corpus] = rows
            except Exception as ex:
                state['errors'][name] = f'{type(ex).__name__}: {ex}'
                traceback.print_exc()
            report.write(output, state)
        if {'sicily-greek', 'lire'} <= data.keys():
            try:
                state['runs']['greek-latin'] = _task(output, 'greek-latin', lambda dst: dict(
                    P9=comparisons.parallels(data['sicily-greek'], data['lire'], dst, args.seed)))
            except Exception as ex:
                state['errors']['greek-latin'] = f'{type(ex).__name__}: {ex}'
                traceback.print_exc()
        state['status'] = 'FINISHED_WITH_ERRORS' if state['errors'] else 'FINISHED'
        report.write(output, state)
        print(f"{state['status']} · {output / 'index.html'}")
        return int(bool(state['errors']))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--research-root', type=Path, default=Path('/srv/research/PictoGlyph/research'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--sources', nargs='+', default=list(SOURCES), choices=SOURCES)
    parser.add_argument('--offline', action='store_true', help='Read only a previously downloaded, verified snapshot')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.cache is None:
        args.cache = args.research_root / 'post-submission/contextual-cache'
    if len(set(args.sources)) != len(args.sources) or not 0 <= args.seed < 2**32:
        parser.error('Use unique sources and an unsigned 32-bit seed')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
