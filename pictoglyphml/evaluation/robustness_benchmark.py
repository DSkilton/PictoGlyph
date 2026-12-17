from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from pictoglyphml.training.visual_research.data import image_path, prepare_image
from pictoglyphml.models.visual import GlyphCNN
from pictoglyphml.models.specialist import ModelConfig, SpecialistModel
from pictoglyphml.evaluation.common_retrieval import prepare_vectors
from pictoglyphml.training.context_research.analysis import SUCCESS, completed_run, read_rows, snapshot, write_csv
from pictoglyphml.training.extended.metrics import classification, ranks
from pictoglyphml.training.queue.configuration import QueueConfiguration
from pictoglyphml.training.queue.integrity import digest

DEFAULT_THREADS = 6
DEFAULT_PER_CLASS = 50
DEFAULT_BATCH = 32
DEFAULT_SEED = 17
DEFAULT_FRACTIONS = (0., .1, .2, .3, .5)
QUERY_BATCH = 128
REFERENCE_BATCH = 8192
FREQUENCY_BOUNDS = (100, 1000, 5000)


def stable_number(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).digest()[:8], 'big')


def select_rows(rows, per_class, seed):
    if per_class < 0:
        raise ValueError('Sample cap must be nonnegative; zero means all validation')
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        if row['id'] in seen:
            raise ValueError('Duplicate observation ID')
        seen.add(row['id'])
        if row['partition'] == 'validation':
            groups[row['label']].append(row)
    chosen = {r['id'] for group in groups.values() for r in sorted(group, key=lambda r: (stable_number(seed, r['id']), r['id']))[:per_class or None]}
    if not chosen:
        raise ValueError('No validation observations')
    return [r for r in rows if r['id'] in chosen]


def damage(images, identifiers, fraction, seed):
    if not 0 <= fraction <= 1 or len(images) != len(identifiers):
        raise ValueError('Invalid occlusion parameters')
    result = images.clone()
    if fraction == 0:
        return result
    height, width = images.shape[-2:]
    side = min(height, width, max(1, round(math.sqrt(fraction) * min(height, width))))
    for i, identifier in enumerate(identifiers):
        y = stable_number(seed, identifier, 'y') % (height - side + 1)
        x = stable_number(seed, identifier, 'x') % (width - side + 1)
        result[i, :, y:y+side, x:x+side] = 1.
    return result


def frequency_band(count):
    for bound in FREQUENCY_BOUNDS:
        if count < bound:
            return f'{max((b for b in FREQUENCY_BOUNDS if b < bound), default=0)}-{bound-1}'
    return f'{FREQUENCY_BOUNDS[-1]}+'


class CheckpointAdapter:
    def __init__(self, config, job, run, rows):
        self.settings = run['settings']
        self.name = job['id']
        self.classes = {k: int(v) for k, v in self.settings['classes'].items()}
        expected = {label: i for i, label in enumerate(sorted({r['label'] for r in rows if r['partition'] == 'train'}))}
        if self.classes != expected:
            raise ValueError('Checkpoint classes do not match the frozen training labels')
        self.size = int(self.settings['size'])
        self.variant = self.settings['variant']
        self.root = Path(job['approval']['image_root']).resolve(strict=True)
        if not self.root.is_relative_to(config.root.parent):
            raise ValueError('Unapproved image root')
        self.checkpoint = run['folder'] / 'best.pt'
        self.sha = run['summary']['checkpoint_sha256']
        source = job['approval']['code_sha256']
        names = ['configuration/learning.py', 'training/visual_research/data.py', 'models/visual.py']
        if job['trainer'] == 'specialist':
            names.append('models/specialist.py')
        for name in names:
            relative = f'pictoglyphml/{name}'
            if digest(config.repository / relative) != source.get(relative):
                raise ValueError(f'Approved inference source changed: {relative}')
        if digest(self.checkpoint) != self.sha:
            raise ValueError('Checkpoint changed')
        state = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        if state['epoch'] != run['summary']['best_epoch']:
            raise ValueError('Checkpoint epoch differs from comparison evidence')
        if job['trainer'] == 'visual':
            self.model = GlyphCNN(len(self.classes), int(self.settings['embedding_dim']))
        elif job['trainer'] == 'specialist':
            if state['config'] != self.settings['model'] or state['classes'] != self.classes or state['release_sha256'] != run['summary']['release_sha256']:
                raise ValueError('Specialist checkpoint configuration mismatch')
            self.model = SpecialistModel(ModelConfig(**state['config']))
        else:
            raise ValueError('Unsupported model adapter')
        self.model.load_state_dict(state['model'], strict=True)
        self.model.eval()

    def load_images(self, rows):
        tensors = []
        for row in rows:
            if row['partition'] != 'validation':
                raise ValueError('Only validation images may be decoded')
            path = image_path(self.root, row['image_path'])
            if digest(path) != row['sha256'].lower():
                raise ValueError(f'Image checksum mismatch: {row["id"]}')
            tensors.append(prepare_image(path, self.size, self.variant))
        return torch.stack(tensors)

    @torch.inference_mode()
    def forward(self, images):
        scores, vectors, *_ = self.model(images)
        if not torch.isfinite(scores).all() or not torch.isfinite(vectors).all():
            raise ValueError('Nonfinite model output')
        return scores, vectors


def aggregate_details(details, field):
    groups = defaultdict(list)
    for row in details:
        groups[(row['job_id'], row['fraction'], row[field])].append(row)
    result = []
    for (job, fraction, key), rows in sorted(groups.items()):
        known = [r for r in rows if r['supported']]
        result.append({'job_id': job, 'fraction': fraction, field: key, 'queries': len(rows), 'supported': len(known), 'accuracy': sum(r['correct'] for r in known)/len(known) if known else None, 'top_1': sum(r['rank'] == 1 for r in rows)/len(rows), 'top_5': sum(0 < r['rank'] <= 5 for r in rows)/len(rows), 'mrr': sum(1/r['rank'] for r in rows if r['rank'])/len(rows)})
    return result


def evaluate_model(adapter, run, rows, selected, fractions, batch, seed):
    reference, _, ref, _, ref_labels, _ = prepare_vectors(run, rows)
    labels = torch.tensor([adapter.classes.get(r['label'], -1) for r in selected])
    inverse = {v: k for k, v in adapter.classes.items()}
    counts = Counter(r['label'] for r in reference)
    ids = [r['id'] for r in selected]
    start = time.perf_counter()
    images = adapter.load_images(selected)
    load_seconds = time.perf_counter() - start
    adapter.forward(images[:min(batch, len(images))])
    metrics, details = [], []
    clean = None
    parameters = sum(p.numel() for p in adapter.model.parameters())
    weights_bytes = sum(p.numel()*p.element_size() for p in adapter.model.parameters())
    for fraction in fractions:
        logits, vectors, forward_seconds = [], [], 0.
        for offset in range(0, len(images), batch):
            x = damage(images[offset:offset+batch], ids[offset:offset+batch], fraction, seed)
            start = time.perf_counter()
            score, vector = adapter.forward(x)
            forward_seconds += time.perf_counter() - start
            logits.append(score)
            vectors.append(vector)
        scores, query = torch.cat(logits), torch.cat(vectors)
        score, _ = classification(scores, labels, len(inverse))
        start = time.perf_counter()
        retrieval, rank_values, nearest = ranks(ref, query, ref_labels, labels, device='cpu', query_batch=QUERY_BATCH, reference_batch=REFERENCE_BATCH)
        retrieval_seconds = time.perf_counter() - start
        pred = scores.argmax(1).tolist()
        correct = [y >= 0 and p == y for y, p in zip(labels.tolist(), pred)]
        if clean is None:
            clean = correct
        side = 0 if fraction == 0 else min(adapter.size, max(1, round(math.sqrt(fraction)*adapter.size)))
        record = {**run['summary'], **{k: score[k] for k in ('accuracy', 'balanced_accuracy', 'macro_f1', 'supported', 'total', 'val_loss')}, **retrieval, 'fraction': fraction, 'actual_canvas_fraction': side**2/adapter.size**2, 'parameters': parameters, 'parameter_bytes': weights_bytes, 'checkpoint_bytes': adapter.checkpoint.stat().st_size, 'image_load_seconds': load_seconds, 'forward_seconds': forward_seconds, 'forward_images_per_second': len(images)/max(forward_seconds, 1e-9), 'retrieval_seconds': retrieval_seconds, 'clean_correct_became_wrong': sum(a and not b for a, b in zip(clean, correct)), 'clean_wrong_became_correct': sum(not a and b for a, b in zip(clean, correct)), 'batch_size': batch, 'cpu_threads': torch.get_num_threads(), 'damage_seed': seed, 'test_evaluated': False}
        metrics.append(record)
        for i, row in enumerate(selected):
            details.append({'job_id': adapter.name, 'fraction': fraction, 'id': row['id'], 'label': row['label'], 'group': row['group'], 'train_support': counts[row['label']], 'frequency_band': frequency_band(counts[row['label']]), 'supported': bool(labels[i] >= 0), 'predicted': inverse[pred[i]], 'correct': correct[i], 'clean_correct': clean[i], 'rank': rank_values[i], 'nearest_id': reference[nearest[i]]['id']})
        print(json.dumps({k: record[k] for k in ('job_id', 'fraction', 'accuracy', 'balanced_accuracy', 'mrr', 'forward_seconds', 'retrieval_seconds')}), flush=True)
    if digest(adapter.checkpoint) != adapter.sha or digest(run['vector_path']) != run['summary']['vectors_sha256']:
        raise ValueError('Model or reference vectors changed during evaluation')
    return metrics, details


def run(config, output, names, per_class, fractions, batch, threads, seed):
    if len(set(names)) != len(names) or not names or batch < 1 or threads < 1 or not fractions or fractions[0] != 0 or sorted(set(fractions)) != list(fractions) or any(not 0 <= f <= 1 for f in fractions):
        raise ValueError('Invalid model list, batch, threads or ordered damage levels')
    jobs = {j['id']: j for j in snapshot(config)}
    selected_runs = []
    for name in names:
        job = jobs.get(name)
        if not job or job['status'] not in SUCCESS or job['trainer'] not in {'visual', 'specialist'}:
            raise ValueError(f'Completed original or specialist checkpoint required: {name}')
        selected_runs.append((job, completed_run(config, job)))
    if len({r['summary']['release_sha256'] for _, r in selected_runs}) != 1:
        raise ValueError('One frozen cohort per invocation')
    if len({(r['settings']['size'], r['settings']['variant']) for _, r in selected_runs}) != 1:
        raise ValueError('Matched preprocessing required')
    rows = read_rows(selected_runs[0][1]['manifest'])
    selected = select_rows(rows, per_class, seed)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output/'validation-sample.csv', [{'id': r['id'], 'label': r['label'], 'group': r['group'], 'sha256': r['sha256']} for r in selected])
    print(f'{len(selected)} matched validation observations; {threads} CPU threads; {len(fractions)} damage levels', flush=True)
    torch.set_num_threads(threads)
    summaries, details = [], []
    with threadpool_limits(limits=threads):
        for job, item in selected_runs:
            adapter = CheckpointAdapter(config, job, item, rows)
            result, detail = evaluate_model(adapter, item, rows, selected, fractions, batch, seed)
            summaries.extend(result)
            details.extend(detail)
            write_csv(output/f'{job["id"]}-predictions.csv', detail)
    write_csv(output/'robustness.csv', summaries)
    for field in ('label', 'group', 'frequency_band'):
        write_csv(output/f'by-{field}.csv', aggregate_details(details, field))
    write_csv(output/'efficiency.csv', [{k: r[k] for k in ('job_id', 'parameters', 'parameter_bytes', 'checkpoint_bytes', 'forward_seconds', 'forward_images_per_second', 'image_load_seconds', 'batch_size', 'cpu_threads')} for r in summaries if r['fraction'] == 0])
    (output/'report.json').write_text(json.dumps({'status': 'COMPLETE', 'sample_sha256': digest(output/'validation-sample.csv'), 'sample_count': len(selected), 'per_class_cap': per_class, 'seed': seed, 'fractions': list(fractions), 'affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None, 'test_evaluated': False, 'protocol': 'CPU float32, identical deterministic white square canvas occlusion, clean saved full train references, matched validation sample; forward timing excludes image I/O, masks and retrieval; sample accuracy is not full validation accuracy', 'models': summaries}, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Robustness report: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Read-only CPU benchmark of completed visual checkpoints')
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--per-class', type=int, default=DEFAULT_PER_CLASS)
    parser.add_argument('--fractions', type=float, nargs='+', default=DEFAULT_FRACTIONS)
    parser.add_argument('--batch-size', type=int, default=DEFAULT_BATCH)
    parser.add_argument('--threads', type=int, default=DEFAULT_THREADS)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    run(QueueConfiguration.defaults(), args.output, args.models, args.per_class, args.fractions, args.batch_size, args.threads, args.seed)


if __name__ == '__main__':
    main()
