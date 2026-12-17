from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from .queue.configuration import QueueConfiguration
from .queue.repository import SQLiteJobRepository

EXISTING = ('modern-cnn', 'modern-specialist-cnn', 'modern-specialist-consistency', 'ancient-cnn', 'joint-cnn', 'historical-hybrid', 'historical-contrastive', 'historical-consistency', 'embedding-baseline', 'modern-to-ancient', 'natural-pairs', 'multimodal-fusion', 'hierarchical-pooling')
NEW = (
    ('modern-near-duplicate-review', 13, 'Modern visual overlap sensitivity', 'CPU: join the frozen overlap screen to saved validation rankings; review candidate pairs and compare flagged/unflagged retrieval; writer separation remains unverified.', ('modern-cnn',)),
    ('modern-geometric-augmentation', 14, 'Modern CNN geometric augmentation', 'Implement training-only seeded rotation, translation, scaling and mild shear; original visual CNN, same split and optimisation budget; no flips, no validation augmentation.', ('modern-cnn',)),
    ('modern-robustness', 15, 'Modern robustness benchmark', 'Compare all selected checkpoints on identical validation-only clean, rotated, translated, scaled and occluded inputs; keep gallery clean; report per-transform classification and retrieval.', ('modern-cnn', 'modern-specialist-cnn', 'modern-specialist-consistency', 'modern-geometric-augmentation')),
    ('modern-embedding-geometry', 16, 'Learned embedding geometry', 'CPU: same development image IDs across models; PCA, UMAP and t-SNE in 2D/3D; add untrained and matched SigLIP2 controls only when available; no test images.', ('modern-cnn', 'modern-specialist-cnn', 'modern-specialist-consistency')),
    ('ancient-metadata-only', 25, 'Ancient metadata-only baseline', 'Train a metadata-only classifier on reviewed observation context; training-fitted encoders, exclude target/identity/source IDs and label-bearing text; compare on the identical ancient validation cohort.', ('ancient-cnn',)),
    ('ancient-multimodal-ablation', 105, 'Ancient metadata fusion ablations', 'Compare visual-only, metadata-only, true multimodal, shuffled-context and missing-context conditions using identical splits and matched evaluation. Implement approved observation adapter first.', ('ancient-cnn', 'ancient-metadata-only', 'multimodal-fusion')),
)
MODELS = ('modern-cnn', 'modern-specialist-cnn', 'modern-specialist-consistency')


def register(config, apply=False):
    if not config.database.is_file():
        raise ValueError('Existing queue missing; refusing to create a replacement')
    repo = SQLiteJobRepository(config)
    known = {row['id']: row for row in repo.list()}
    missing = set(EXISTING) - known.keys()
    if missing:
        raise ValueError(f'Expected existing jobs missing: {sorted(missing)}')
    if repo.has_running():
        raise ValueError('Wait for the current queue job to finish before registration')
    for job_id, priority, title, instruction, dependencies in NEW:
        if job_id in known:
            job = repo.get(job_id)
            if (job.priority, job.title, job.instruction, job.dependencies, job.trainer, job.parameters) != (priority, title, instruction, dependencies, None, {}):
                raise ValueError(f'Existing job differs: {job_id}; no automatic overwrite')
    for job_id, priority, title, instruction, dependencies in NEW:
        if job_id in known:
            print(f'EXISTS {job_id}: {known[job_id]["status"]}')
        elif apply:
            repo.add(job_id, title, instruction, priority, None, dependencies, {})
            print(f'ADDED  {job_id}: PLANNED (manual CPU work or adapter required)')
        else:
            print(f'PLAN   {job_id}: {title}')
    for job_id in EXISTING:
        row = known[job_id]
        print(f'KEEP   {job_id}: {row["status"]}')
    print('No approvals, execution or completed-job changes performed.')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def unique_index(rows, field):
    result = {row[field]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f'Duplicate {field}')
    return result


def retrieval_summary(rows):
    ranks = [int(row['rank']) for row in rows]
    if any(rank < 1 for rank in ranks):
        raise ValueError('Expected supported positive retrieval ranks')
    n = len(ranks)
    return {'queries': n, 'top_1': sum(r == 1 for r in ranks)/n if n else None, 'top_5': sum(r <= 5 for r in ranks)/n if n else None, 'mrr': math.fsum(1/r for r in ranks)/n if n else None}


def overlap_report(root, overlap):
    release = root / 'releases/modern-v1-approved/manifest.csv'
    sha = digest(release)
    rows = read_csv(release)
    refs = unique_index([r for r in rows if r['partition'] == 'train'], 'id')
    queries = unique_index([r for r in rows if r['partition'] == 'validation'], 'id')
    model = root / 'checkpoints/modern-cnn'
    status = read_json(model / 'status.json')
    evaluation = model / f'validation-epoch-{status["epochs_completed"]}'
    metrics_path = evaluation / 'metrics.json'
    rankings_path = evaluation / 'rankings.csv'
    screen_path = overlap / 'summary.json'
    nearest_path = overlap / 'nearest-review.csv'
    metrics, screen = read_json(metrics_path), read_json(screen_path)
    if metrics['manifest_sha256'] != sha or screen['manifest_sha256'] != sha or screen['test_images_read'] != 0 or status['test_evaluated'] is not False:
        raise ValueError('Release or evaluation scope mismatch')
    if metrics['query_partition'] != 'validation' or metrics['reference_partition'] != 'train' or metrics['unsupported_queries'] != 0:
        raise ValueError('Expected supported train-gallery validation retrieval')
    if metrics['checkpoint_sha256'] != digest(model / 'best.pt'):
        raise ValueError('Checkpoint checksum mismatch')
    nearest = unique_index(read_csv(nearest_path), 'validation_id')
    rankings = unique_index(read_csv(rankings_path), 'query_id')
    if set(nearest) != set(rankings) or set(nearest) != set(queries):
        raise ValueError('Validation ID sets differ')
    flagged, unflagged = [], []
    for identifier, row in rankings.items():
        n = nearest[identifier]
        if row['label'] != queries[identifier]['label'] or n['validation_label'] != row['label'] or row['top_id'] not in refs or n['train_id'] not in refs or n['train_label'] != refs[n['train_id']]['label']:
            raise ValueError(f'Unexpected query/reference evidence: {identifier}')
        flag = n['review_candidate'].casefold()
        if flag not in {'true', 'false'} or (flag == 'true') != (int(n['dhash_distance']) <= screen['dhash_threshold']):
            raise ValueError('Invalid review candidate flag')
        (flagged if flag == 'true' else unflagged).append(row)
    if len(flagged) != screen['validation_near_hash_candidates']:
        raise ValueError('Flagged count mismatch')
    overall = retrieval_summary(list(rankings.values()))
    if overall['queries'] != metrics['queries'] or any(not math.isclose(overall[k], metrics[k], abs_tol=1e-7) for k in ('top_1', 'top_5', 'mrr')):
        raise ValueError('Rankings do not reproduce reported metrics')
    return {'manifest_sha256': sha, 'input_sha256': {str(p): digest(p) for p in (metrics_path, rankings_path, screen_path, nearest_path)}, 'all': overall, 'flagged': retrieval_summary(flagged), 'unflagged': retrieval_summary(unflagged), 'limitations': ['Flags are heuristic, not confirmed duplicates.', 'Retrieval only; no per-image classifier predictions used.', 'Excluding flagged queries does not retrain the model or establish writer separation.']}


def robustness_report(root):
    report = {}
    release_sha = digest(root / "releases/modern-v1-approved/manifest.csv")
    configurations = []
    for name in MODELS[1:]:
        model = root / 'checkpoints' / name
        status = read_json(model / 'status.json')
        config = read_json(model / 'configuration.json')
        configurations.append(config)
        if config['release_sha256'] != release_sha:
            raise ValueError(f'Release mismatch: {name}')
        if status['test_evaluated'] is not False or status['checkpoint_sha256'] != digest(model / 'best.pt'):
            raise ValueError(f'Unexpected evaluation scope/checkpoint for {name}')
        report[name] = {'best_epoch': status['best_epoch'], 'checkpoint_sha256': status['checkpoint_sha256'], 'status_sha256': digest(model / 'status.json'), 'occlusion': status['occlusion']}
    for key in ('seed', 'batch_size', 'variant', 'model', 'occlusion', 'contrastive_weight'):
        if configurations[0].get(key) != configurations[1].get(key):
            raise ValueError(f'Specialist evaluation configuration differs: {key}')
    a, b = (report[name]['occlusion'] for name in MODELS[1:])
    if set(a) != set(b):
        raise ValueError('Occlusion conditions differ')
    changes = {}
    for fraction in sorted(a, key=float):
        if any(a[fraction][k] != b[fraction][k] for k in ('supported', 'total')):
            raise ValueError('Occlusion query coverage differs')
        changes[fraction] = {k: b[fraction][k] - a[fraction][k] for k in ('accuracy', 'macro_accuracy', 'mrr', 'retrieval_top5')}
    return {'models': report, 'consistency_minus_specialist': changes, 'limitations': ['Best saved checkpoints; confirm evaluation configuration and masks match before causal claims.', 'Original Modern CNN and geometric robustness not included in this existing occlusion evaluation.', 'Single-seed descriptive comparison.']}


def analyse(root, overlap, output):
    result = {'visual_overlap': overlap_report(root, overlap), 'existing_occlusion': robustness_report(root), 'test_images_read': 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result, indent=2, allow_nan=False))


def main():
    defaults = QueueConfiguration.defaults()
    parser = argparse.ArgumentParser(description='Register P0 research instructions and analyse saved modern development evidence')
    parser.add_argument('--root', type=Path, default=defaults.root)
    parser.add_argument('--repo', type=Path, default=defaults.repository)
    commands = parser.add_subparsers(dest='action', required=True)
    plan = commands.add_parser('register')
    plan.add_argument('--apply', action='store_true')
    analysis = commands.add_parser('analyse')
    analysis.add_argument('--overlap', type=Path, required=True)
    analysis.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = QueueConfiguration(args.root, args.repo)
    if not config.database.is_file():
        parser.error('Existing queue missing; check native mount')
    if args.action == 'register':
        register(config, args.apply)
    else:
        analyse(config.root, args.overlap.resolve(strict=True), args.output.resolve())


if __name__ == '__main__':
    main()
