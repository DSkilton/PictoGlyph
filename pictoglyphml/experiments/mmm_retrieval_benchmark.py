from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pictoglyphml.monitoring.experiment import Experiment, canonical_hash, set_all_seeds, output_lock
from pictoglyphml.monitoring.callbacks import make_callbacks
from pictoglyphml.monitoring.visualisation import confusion_report, run_projections_for_vectors

MODEL = 'google/siglip2-base-patch16-naflex'
REVISION = 'b53b807d3a2d5e2b3911292f2d69e5341cdc064c'
VARIANTS = ('rgb', 'shape')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def source_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Path outside source: {relative}')
    return path


def split_rows(rows, seed):
    parents = {}

    def find(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            key = parents[key]
        return key

    def union(left, right):
        a, b = sorted((find(left), find(right)))
        parents[b] = a

    by_hash = defaultdict(list)
    paths = set()
    for row in rows:
        if not all(row.get(k) for k in ('relative_path', 'source_document', 'gardiner_label', 'sha256')):
            raise ValueError('Missing required MMM manifest field')
        if row['relative_path'] in paths:
            raise ValueError('Repeated manifest path')
        paths.add(row['relative_path'])
        if len(row['sha256']) != 64 or any(c not in '0123456789abcdef' for c in row['sha256']):
            raise ValueError('Invalid SHA-256')
        find(row['source_document'])
        by_hash[row['sha256']].append(row)
    for members in by_hash.values():
        for row in members[1:]:
            union(members[0]['source_document'], row['source_document'])
    groups = sorted({find(key) for key in parents}, key=lambda g: (hashlib.sha256(f'{seed}:{g}'.encode()).hexdigest(), g))
    if len(groups) < 3:
        raise ValueError('At least three independent document groups required')
    count = min((len(groups) - 1) // 2, max(1, round(len(groups) * .2)))
    assignments = {g: 'test' if i < count else 'validation' if i < 2 * count else 'reference' for i, g in enumerate(groups)}
    result = []
    for checksum, members in sorted(by_hash.items()):
        labels = {row['gardiner_label'] for row in members}
        for i, row in enumerate(sorted(members, key=lambda r: r['relative_path'])):
            group = find(row['source_document'])
            status = 'CONFLICTING_LABELS' if len(labels) != 1 else 'DUPLICATE' if i else 'ELIGIBLE'
            result.append({**row, 'document_component': group, 'partition': assignments[group], 'benchmark_status': status})
    return result


def plan(manifest, output, seed):
    rows = read_csv(manifest)
    if not rows:
        raise ValueError('Empty manifest')
    planned = split_rows(rows, seed)
    active = [r for r in planned if r['benchmark_status'] == 'ELIGIBLE']
    refs = {r['gardiner_label'] for r in active if r['partition'] == 'reference'}
    summary = {'manifest_sha256': sha256(manifest), 'seed': seed, 'counts': dict(Counter(r['benchmark_status'] for r in planned)), 'partitions': {}}
    for part in ('reference', 'validation', 'test'):
        selected = [r for r in active if r['partition'] == part]
        if not selected:
            raise ValueError(f'No eligible records in {part}')
        summary['partitions'][part] = {'images': len(selected), 'groups': len({r['document_component'] for r in selected}), 'labels': len({r['gardiner_label'] for r in selected}), 'unsupported_queries': sum(r['gardiner_label'] not in refs for r in selected), 'unsupported_labels': sorted({r['gardiner_label'] for r in selected} - refs), 'label_counts': dict(sorted(Counter(r['gardiner_label'] for r in selected).items())), 'style_counts': dict(sorted(Counter(r['style'] for r in selected).items()))}
    summary['note'] = 'Exact-byte duplicates grouped; document ID grouped across styles. Near duplicates and cross-dataset overlap not established. Source labels unverified; no training approval.'
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'split_summary.json').exists():
        if json.loads((output / 'split_summary.json').read_text()) != summary or read_csv(output / 'split.csv') != planned:
            raise ValueError('Existing split differs: choose a new output directory')
    else:
        write_csv(output / 'split.csv', planned, list(planned[0]))
        write_json(output / 'split_summary.json', summary)
    return active


def normalise(array):
    array = np.asarray(array, dtype=np.float32)
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    if not np.isfinite(array).all() or not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError('Invalid embedding')
    return array / norms


def open_cache(output):
    conn = sqlite3.connect(output / 'embeddings.sqlite3')
    conn.execute('CREATE TABLE IF NOT EXISTS vectors (profile TEXT, checksum TEXT, variant TEXT, dimension INTEGER NOT NULL, vector BLOB NOT NULL, PRIMARY KEY(profile, checksum, variant))')
    return conn


def load_profile(output):
    profile = json.loads((output / 'embedding_profile.json').read_text())
    key = profile.pop('profile_sha256')
    if key != hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest():
        raise ValueError('Profile hash mismatch')
    if profile['split_sha256'] != sha256(output / 'split.csv'):
        raise ValueError('Split changed since embedding generation')
    return key


def embed(rows, root, output, batch_size, run):
    import inspect
    import PIL
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Siglip2Model
    from pictoglyphml.service.app.services.image_preprocessing import preprocess_shape

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    profile = {'model': MODEL, 'revision': REVISION, 'variants': ['RGB', 'existing preprocess_shape'], 'shape_code_sha256': sha256(Path(inspect.getfile(preprocess_shape))), 'implementation_sha256': sha256(Path(__file__)), 'split_sha256': sha256(output / 'split.csv'), 'dtype': 'float16 model; float32 L2-normalised features', 'torch': str(torch.__version__), 'transformers': transformers.__version__, 'pillow': PIL.__version__, 'batch_size': batch_size, 'device': torch.cuda.get_device_name(0)}
    key = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    profile['profile_sha256'] = key
    profile_path = output / 'embedding_profile.json'
    if profile_path.exists() and json.loads(profile_path.read_text()) != profile:
        raise ValueError('Embedding profile changed: use a new output directory')
    write_json(profile_path, profile)
    run.record_artifact(profile_path, 'embedding_profile')
    errors = []
    with closing(open_cache(output)) as conn:
        existing = {(h, v) for h, v in conn.execute('SELECT checksum, variant FROM vectors WHERE profile=?', (key,))}
        pending = [r for r in rows if any((r['sha256'], v) not in existing for v in VARIANTS)]
        run.event('embedding_inventory', scalars={'images/total': len(rows), 'images/cached': len(rows) - len(pending), 'images/pending': len(pending)})
        if not pending:
            print('All vectors cached', flush=True)
            write_csv(run.directory / 'embedding_errors.csv', [], ['relative_path', 'error'])
            run.record_artifact(run.directory / 'embedding_errors.csv', 'embedding_errors')
            return
        run.event('model_loading', model=MODEL, revision=REVISION)
        processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
        model = Siglip2Model.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float16).to('cuda').eval()

        def infer(items):
            images = []
            for row in items:
                path = source_path(root, row['relative_path'])
                if sha256(path) != row['sha256']:
                    raise ValueError(f'Source checksum changed: {path}')
                with Image.open(path) as image:
                    if image.width * image.height > 60_000_000:
                        raise ValueError('Image exceeds pixel cap')
                    images.append(image.convert('RGB'))
            records = []
            for variant in VARIANTS:
                prepared = images if variant == 'rgb' else [preprocess_shape(image).image for image in images]
                inputs = {k: v.to('cuda') for k, v in processor(images=prepared, return_tensors='pt').items()}
                with torch.inference_mode():
                    features = model.get_image_features(**inputs)
                    features = features if torch.is_tensor(features) else features.pooler_output
                    vectors = normalise(features.float().cpu().numpy())
                if vectors.ndim != 2 or vectors.shape[0] != len(items):
                    raise ValueError('Unexpected embedding shape')
                records.extend((key, row['sha256'], variant, len(vector), vector.astype('<f4').tobytes()) for row, vector in zip(items, vectors))
            conn.executemany('INSERT OR REPLACE INTO vectors VALUES (?,?,?,?,?)', records)
            conn.commit()

        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            try:
                infer(batch)
            except Exception as exc:
                run.event('batch_retry', step=start, error=f'{type(exc).__name__}: {exc}', batch_size=len(batch))
                torch.cuda.empty_cache()
                for row in batch:
                    try:
                        infer([row])
                    except Exception as exc:
                        errors.append({'relative_path': row['relative_path'], 'error': f'{type(exc).__name__}: {exc}'})
                        run.event('image_failed', **errors[-1])
            if start % (batch_size * 20) == 0 or start + batch_size >= len(pending):
                processed = min(start + batch_size, len(pending))
                print(f'{processed}/{len(pending)} uncached images; errors={len(errors)}', flush=True)
                elapsed = max(0.001, time.monotonic() - run.clock)
                run.event('embedding_progress', step=processed, scalars={'images/processed': processed, 'images/errors': len(errors), 'images/throughput_since_run_start': processed / elapsed})
            write_csv(run.directory / 'embedding_errors.csv', errors, ['relative_path', 'error'])
    run.record_artifact(run.directory / 'embedding_errors.csv', 'embedding_errors')
    if errors:
        raise RuntimeError(f'{len(errors)} image failures; inspect run directory embedding_errors.csv and resume before evaluation')


def rank_queries(queries, refs, q_vectors, r_vectors, method):
    labels = np.array([r['gardiner_label'] for r in refs])
    results = []
    for start in range(0, len(queries), 128):
        scores = q_vectors[start:start + 128] @ r_vectors.T
        for query, score in zip(queries[start:start + 128], scores):
            order = np.argsort(-score, kind='stable')
            matching = np.flatnonzero(labels[order] == query['gardiner_label'])
            rank = int(matching[0]) + 1 if len(matching) else 0
            top = int(order[0])
            expected = int(order[rank - 1]) if rank else None
            results.append({'method': method, 'query_path': query['relative_path'], 'query_label': query['gardiner_label'], 'query_style': query['style'], 'query_document': query['source_document'], 'predicted_label': refs[top]['gardiner_label'], 'predicted_path': refs[top]['relative_path'], 'similarity': float(score[top]), 'expected_path': refs[expected]['relative_path'] if expected is not None else '', 'expected_similarity': float(score[expected]) if expected is not None else '', 'rank': rank, 'supported': bool(rank)})
    return results


def metrics(rows):
    supported = [r for r in rows if r['supported']]
    def rates(items):
        n = len(items)
        return {'queries': n, **{f'top_{k}': sum(0 < r['rank'] <= k for r in items) / n if n else None for k in (1, 5, 10)}, 'mrr': sum(1 / r['rank'] for r in items if r['rank']) / n if n else None}
    by_label, by_style, by_document = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in supported:
        by_label[row['query_label']].append(row)
        by_style[row['query_style']].append(row)
        by_document[row['query_document']].append(row)
    return {'all_queries': rates(rows), 'supported_queries': rates(supported), 'unsupported_queries': len(rows) - len(supported), 'macro_top_1_supported': float(np.mean([rates(items)['top_1'] for items in by_label.values()])) if by_label else None, 'per_label': {label: rates(items) for label, items in sorted(by_label.items())}, 'per_style': {style: rates(items) for style, items in sorted(by_style.items())}, 'per_document': {doc: rates(items) for doc, items in sorted(by_document.items())}}


def contact_sheet(rows, root, path):
    from PIL import Image, ImageDraw, ImageOps
    failures = [r for r in rows if r['supported'] and r['rank'] != 1][:36]
    if not failures:
        return
    sheet = Image.new('RGB', (600, 130 * len(failures)), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(failures):
        for j, (field, label) in enumerate((('query_path', row['query_label']), ('predicted_path', row['predicted_label']), ('expected_path', row['query_label']))):
            with Image.open(source_path(root, row[field])) as img:
                thumb = ImageOps.contain(img.convert('RGB'), (180, 94))
            sheet.paste(thumb, (j * 200 + (200 - thumb.width) // 2, i * 130))
            draw.text((j * 200 + 4, i * 130 + 96), f'{["Query", "Top match", "Expected"][j]}: {label}', fill='black')
        draw.text((4, i * 130 + 111), f'Rank {row["rank"]}; similarity {row["similarity"]:.4f}', fill='black')
    sheet.save(path)


def evaluate(rows, root, output, partition, run, projections=False, projection_limit=2000, seed=17):
    key = load_profile(output)
    run.record_artifact(output / 'embedding_profile.json', 'embedding_profile_used')
    refs = sorted((r for r in rows if r['partition'] == 'reference'), key=lambda r: r['relative_path'])
    queries = sorted((r for r in rows if r['partition'] == partition), key=lambda r: r['relative_path'])
    print('Verifying source checksums for reference and query images...', flush=True)
    for row in refs + queries:
        if sha256(source_path(root, row['relative_path'])) != row['sha256']:
            raise ValueError(f'Source checksum changed: {row["relative_path"]}')
    with closing(open_cache(output)) as conn:
        cache = {(h, v): np.frombuffer(b, dtype='<f4', count=d) for h, v, d, b in conn.execute('SELECT checksum, variant, dimension, vector FROM vectors WHERE profile=?', (key,))}
    missing = [(r['relative_path'], v) for r in refs + queries for v in VARIANTS if (r['sha256'], v) not in cache]
    if missing:
        raise ValueError(f'{len(missing)} missing vectors; complete embedding stage first')
    q = {v: normalise(np.stack([cache[r['sha256'], v] for r in queries])) for v in VARIANTS}
    r = {v: normalise(np.stack([cache[row['sha256'], v] for row in refs])) for v in VARIANTS}
    q['combined'] = normalise(np.concatenate([q[v] for v in VARIANTS], axis=1))
    r['combined'] = normalise(np.concatenate([r[v] for v in VARIANTS], axis=1))
    dest = run.directory / f'evaluation-{partition}'
    dest.mkdir(exist_ok=True)
    summary = {'partition': partition, 'reference_images': len(refs), 'profile_sha256': key, 'experiments': {}, 'note': 'Source-label retrieval agreement, not independent ground truth. Fixed equal-weight fusion; no training or test-set tuning. Exact-byte and document grouping only.'}
    for method in ('rgb', 'shape', 'combined'):
        run.event('retrieval_started', method=method, partition=partition)
        predictions = rank_queries(queries, refs, q[method], r[method], method)
        write_csv(dest / f'{method}_predictions.csv', predictions, list(predictions[0]))
        summary['experiments'][method] = metrics(predictions)
        run.record_artifact(dest / f'{method}_predictions.csv', f'{method}_predictions')
        failures = [row for row in predictions if row['rank'] != 1]
        write_csv(dest / f'{method}_failures.csv', failures, list(predictions[0]))
        run.record_artifact(dest / f'{method}_failures.csv', f'{method}_failures')
        contact_sheet(predictions, root, dest / f'{method}_failures.png')
        if (dest / f'{method}_failures.png').exists():
            run.record_artifact(dest / f'{method}_failures.png', f'{method}_failure_sheet')
        confusion_report(predictions, dest, method, run)
        scores = summary['experiments'][method]
        cohort = canonical_hash({'split': sha256(output / 'split.csv'), 'partition': partition, 'protocol': 'exact-sign-image-retrieval-v1'})
        run.record_result(partition, method, {**scores['all_queries'], 'macro_top_1_supported': scores['macro_top_1_supported'], 'unsupported_queries': scores['unsupported_queries'], **{f'supported_{k}': v for k, v in scores['supported_queries'].items()}}, cohort)
        if projections and partition == 'validation':
            run_projections_for_vectors(r[method], refs, dest, method, run, seed, projection_limit)
    if projections and partition == 'test':
        run.event('projection_skipped', reason='Reference projections belong to validation, not held-out testing')
    write_json(dest / 'metrics.json', summary)
    run.record_artifact(dest / 'metrics.json', 'evaluation_metrics')
    print(json.dumps({m: {k: v for k, v in s.items() if k not in ('per_label', 'per_style', 'per_document')} for m, s in summary['experiments'].items()}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description='MMM document-disjoint frozen SigLIP2 retrieval benchmark')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('plan', 'embed', 'evaluate', 'all'), default='all')
    parser.add_argument('--partition', choices=('validation', 'test'), default='validation')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--tensorboard', action='store_true')
    parser.add_argument('--projections', action='store_true')
    parser.add_argument('--projection-limit', type=int, default=2000)
    parser.add_argument('--resource-interval', type=float, default=10)
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.resolve().is_relative_to(args.source_root.resolve()):
        parser.error('Positive batch size and output outside original source required')
    if args.projection_limit < 4 or not np.isfinite(args.resource_interval) or args.resource_interval < 1:
        parser.error('Projection limit must be at least 4; resource interval must be at least one second')
    from pictoglyphml.monitoring import experiment, callbacks, visualisation, training
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(model=MODEL, model_revision=REVISION, variants=['rgb', 'shape', 'combined'], loss=None, optimiser=None, mode='frozen_inference')
    sources = [Path(__file__), *[Path(m.__file__) for m in (experiment, callbacks, visualisation, training)]]
    with output_lock(args.output), Experiment(args.output / 'runs', f'mmm-siglip2-{args.stage}-{args.partition}', config, make_callbacks(args.tensorboard, args.resource_interval), inputs={'manifest': args.manifest}, source_files=sources) as run:
        print(f'Run: {run.directory}', flush=True)
        rows = plan(args.manifest, args.output, args.seed)
        run.record_artifact(args.output / 'split.csv', 'split')
        run.record_artifact(args.output / 'split_summary.json', 'split_summary')
        print((args.output / 'split_summary.json').read_text(), flush=True)
        if args.stage in ('embed', 'all'):
            set_all_seeds(args.seed)
            embed(rows, args.source_root, args.output, args.batch_size, run)
        if args.stage in ('evaluate', 'all'):
            evaluate(rows, args.source_root, args.output, args.partition, run, args.projections, args.projection_limit, args.seed)


if __name__ == '__main__':
    main()
