"""Train occurrence projections on cached augmented views; keep historical occurrences distinct."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import pg_research_common as c
from . import pg_symbol_sets as h
from . import pg_image_augmentation as a
from .pg_observation_learning import ModalityFusionEncoder


INPUT_FILES = ('configuration.json', 'augmentation_audit.json', 'occurrence_index.jsonl', 'augmentation_manifest.jsonl', 'occurrence_vectors.npz', 'view_vectors.npz')
STRATEGIES = ('original', 'sampled', 'pooled', 'consistency')
METRICS = ('top_1', 'top_5', 'top_10', 'mrr', 'macro_top_1')


def jsonl(path):
    with path.open(encoding='utf-8') as source:
        return [json.loads(line) for line in source if line.strip()]


class CachedViews:
    def __init__(self, data, directory):
        directory = Path(directory)
        self.hashes = {name: c.sha(directory / name) for name in INPUT_FILES}
        configuration = json.loads((directory / 'configuration.json').read_text())
        if configuration['original_matrix_sha256'] != a.matrix_hash(data.x) or configuration['metadata_matrix_sha256'] != a.matrix_hash(data.m):
            raise ValueError('Augmentation cache does not match current original/metadata matrices')
        index = jsonl(directory / 'occurrence_index.jsonl')
        if len(index) != len(data.rows) or any(entry != {'row': i, 'source_record': row} for i, (entry, row) in enumerate(zip(index, data.rows))):
            raise ValueError('Augmentation occurrence index mismatch')
        if any(row['partition'] != ('reference' if i < data.n else 'validation') for i, row in enumerate(data.rows)):
            raise ValueError('Unexpected partition in original dataset')
        with np.load(directory / 'occurrence_vectors.npz', allow_pickle=False) as source:
            original, pooled, counts = source['original'], source['pooled'], source['synthetic_counts']
            if not np.array_equal(source['sha256'], [row['sha256'] for row in data.rows]) or not np.array_equal(source['partition'], [row['partition'] for row in data.rows]):
                raise ValueError('Augmentation parent identities or partitions mismatch')
            if not np.array_equal(original, data.x.cpu().numpy()) or not np.array_equal(source['metadata'], data.m.cpu().numpy()):
                raise ValueError('Augmentation original or metadata values mismatch')
        with np.load(directory / 'view_vectors.npz', allow_pickle=False) as source:
            parent, view_ids, vectors = source['parent_row'], source['view_id'], source['vectors']
        if parent.ndim != 1 or parent.dtype.kind not in 'iu' or len(parent) == 0 or np.any(parent < 0) or np.any(parent >= data.n):
            raise ValueError('Synthetic view contains invalid or non-reference parent')
        if vectors.shape != (len(parent), original.shape[1]) or view_ids.shape != parent.shape or len(set(view_ids.tolist())) != len(parent):
            raise ValueError('Invalid synthetic vector index')
        if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise ValueError('Invalid synthetic vector values')
        records = jsonl(directory / 'augmentation_manifest.jsonl')
        if len(records) != len(parent):
            raise ValueError('Synthetic manifest length mismatch')
        for i, record in enumerate(records):
            j = int(parent[i]); row = data.rows[j]
            expected = {'view_id': str(view_ids[i]), 'parent_row': j, 'parent_sha256': row['sha256'], 'parent_occurrence_id': row['sha256'], 'source_document': row['source_document'], 'document_component': row['document_component'], 'partition': 'reference', 'synthetic': True, 'metadata': {k: row.get(k) for k in c.METADATA_FIELDS}}
            if any(record.get(key) != value for key, value in expected.items()):
                raise ValueError('Synthetic manifest identity, partition or metadata mismatch')
        actual_counts = np.bincount(parent, minlength=len(original))
        if counts.shape != actual_counts.shape or not np.array_equal(counts, actual_counts):
            raise ValueError('Synthetic counts mismatch')
        sums = original.copy(); np.add.at(sums, parent, vectors)
        expected_pooled = a.normalise(sums); expected_pooled[data.n:] = original[data.n:]
        if pooled.shape != original.shape or not np.allclose(pooled, expected_pooled, atol=2e-6, rtol=2e-6) or not np.array_equal(pooled[data.n:], original[data.n:]):
            raise ValueError('Pooled vectors mismatch or changed validation vectors')
        audit = json.loads((directory / 'augmentation_audit.json').read_text())
        expected_audit = {'reference_parents': data.n, 'validation_originals': len(data.rows)-data.n, 'synthetic_views': len(parent), 'validation_augmented': 0, 'test_augmented': 0}
        if any(audit.get(k) != v for k, v in expected_audit.items()):
            raise ValueError('Augmentation audit mismatch')
        order = np.argsort(parent, kind='stable')
        self.offsets = np.concatenate(([0], np.cumsum(actual_counts[:data.n])))
        self.counts = actual_counts[:data.n]
        self.vectors = torch.from_numpy(vectors[order].astype(np.float32, copy=False)).to(data.device)
        self.pooled = torch.from_numpy(pooled.astype(np.float32, copy=False)).to(data.device)
        self.audit = audit

    def sample(self, data, ids, rng):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= data.n):
            raise ValueError('Only reference parents may be sampled')
        chosen = self.counts[ids] > 0
        result = data.x[data.subset(ids)].clone()
        available = ids[chosen]
        if len(available):
            index = self.offsets[available] + rng.integers(self.counts[available])
            result[data.subset(np.flatnonzero(chosen))] = self.vectors[data.subset(index)]
        return result, torch.as_tensor(chosen, device=data.device)


def forward(model, x, metadata, present):
    return model(x, metadata, x.new_zeros((len(x), 0)), present, torch.zeros_like(present))


def supervised_loss(result, target, weights, present, fused):
    loss = F.cross_entropy(result['logits'], target, weight=weights)
    if fused:
        loss = loss + .25 * F.cross_entropy(result['visual_logits'], target, weight=weights)
        if present.any():
            loss = loss + .5 * F.cross_entropy(result['metadata_logits'][present], target[present], weight=weights)
    return loss


def train(data, views, args, seed, modality, strategy, directory):
    if modality not in ('visual', 'fused') or strategy not in STRATEGIES:
        raise ValueError('Unknown training arm')
    c.seed_all(seed)
    directory.mkdir(parents=True, exist_ok=False)
    fused = modality == 'fused'
    model = ModalityFusionEncoder(data.x.shape[1], data.m.shape[1], 0, len(data.classes), 'gated' if fused else 'visual', args.embedding_dimension).to(data.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    weights = torch.bincount(data.y[:data.n], minlength=len(data.classes)).float().rsqrt()
    parent_rng = np.random.default_rng(seed)
    view_rng = np.random.default_rng(seed + 30000)
    history = []; updates = 0
    for epoch in range(args.epochs):
        model.train(); totals = []; sampled = 0
        order = parent_rng.permutation(data.n)
        for start in range(0, data.n, args.batch_size):
            rows = order[start:start+args.batch_size]; ids = data.subset(rows)
            original = data.x[ids]; metadata = data.m[ids]; target = data.y[ids]
            keep = torch.as_tensor(np.random.default_rng(seed + epoch*100000 + start).random(len(ids)) >= args.metadata_dropout, device=data.device)
            present = metadata.ne(0).any(1) & keep
            first, second = original, original
            if strategy == 'pooled':
                first = second = views.pooled[ids]
            elif strategy in ('sampled', 'consistency'):
                second, mask = views.sample(data, rows, view_rng); sampled += int(mask.sum())
            left, right = forward(model, first, metadata, present), forward(model, second, metadata, present)
            classification = (supervised_loss(left, target, weights, present, fused) + supervised_loss(right, target, weights, present, fused)) / 2
            consistency = classification.new_zeros(())
            if strategy == 'consistency' and mask.any():
                consistency = (1 - F.cosine_similarity(left['combined'][mask], right['combined'][mask], dim=1)).mean()
            loss = classification + args.consistency_weight * consistency
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); updates += 1
            totals.append([float(v.detach()) for v in (loss, classification, consistency)])
        mean = np.mean(totals, axis=0)
        history.append(dict(epoch=epoch+1, loss=float(mean[0]), classification=float(mean[1]), consistency=float(mean[2]), sampled_synthetic_parents=sampled))
        if epoch == 0 or (epoch+1) % 10 == 0 or epoch+1 == args.epochs:
            print(f'{seed} {modality}/{strategy} epoch={epoch+1} loss={mean[0]:.4f} consistency={mean[2]:.4f}', flush=True)
    model.eval()
    c.save(directory / 'model.pt', {'model': model.state_dict(), 'mode': model.mode, 'classes': data.classes, 'dimension': args.embedding_dimension, 'image_dim': data.x.shape[1], 'metadata_dim': data.m.shape[1], 'neighbour_dim': 0})
    c.write_json(directory / 'training.json', {'history': history, 'updates': updates, 'parent_draws': data.n*args.epochs, 'supervised_views': 2*data.n*args.epochs, 'selection': 'fixed final epoch; reference only'})
    return model


@torch.no_grad()
def encode(data, matrix, model, batch_size):
    parts = []
    for ids in data.subset(np.arange(len(data.rows))).split(batch_size):
        metadata = data.m[ids]
        result = forward(model, matrix[ids], metadata, metadata.ne(0).any(1))
        parts.append({k: v for k, v in result.items() if k in ('visual', 'metadata', 'combined', 'gate')})
    outputs = {k: torch.cat([part[k] for part in parts]) for k in parts[0]}
    if any(not torch.isfinite(v).all() for v in outputs.values()):
        raise ValueError('Non-finite trained embedding')
    return outputs


def support_membership(data, supports):
    return {data.classes[k]: [{'row': i, 'sha256': data.rows[i]['sha256'], 'document_component': data.rows[i]['document_component']} for i in ids] for k, ids in supports.items()}


def run(data, views, args):
    groups = h.all_reference_groups(data)
    counts = sorted(set(args.support_counts)); common = [k for k, v in groups.items() if len(v) >= max(counts)]
    a.verify_hierarchy(data, args.hierarchy)
    meta = data.m[:data.n]; observed = meta.ne(0).any(1)
    use_metadata = bool(observed.any()) and len(torch.unique(meta[observed], dim=0)) >= 2
    supports_by_seed = {}
    for seed in args.seeds:
        supports = h.nested_supports(groups, seed)
        saved = json.loads((args.hierarchy / f'seed-{seed}' / 'support_membership.json').read_text())
        if saved != support_membership(data, supports):
            raise ValueError('Reference support selection differs from previous hierarchy')
        supports_by_seed[seed] = supports
    args.output.mkdir(parents=True, exist_ok=False)
    c.write_json(args.output / 'configuration.json', {'status': 'DEVELOPMENT_VALIDATION_ONLY', 'arguments': {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}, 'augmentation_input_sha256': views.hashes, 'hierarchy_configuration_sha256': c.sha(args.hierarchy / 'hierarchy_configuration.json'), 'implementation_sha256': c.sha(__file__), 'original_matrix_sha256': a.matrix_hash(data.x), 'metadata_matrix_sha256': a.matrix_hash(data.m), 'reference_parents': data.n, 'validation_originals': len(data.rows)-data.n, 'synthetic_views': len(views.vectors), 'metadata_arms_enabled': use_metadata, 'common_cohort_classes': [data.classes[k] for k in common], 'torch': str(torch.__version__), 'note': 'Matched parent draws, two supervised forward passes per parent and update counts; consistency adds a cosine loss, not cross-modal alignment. Frozen SigLIP2. All validation queries are original views. No reserved test data.'})
    with (args.output / 'occurrence_index.jsonl').open('w', encoding='utf-8') as f:
        for i,row in enumerate(data.rows): f.write(json.dumps({'row': i, 'source_record': row}, ensure_ascii=False)+'\n')
    runs = []
    for seed in args.seeds:
        folder = args.output / f'seed-{seed}'; folder.mkdir()
        supports = supports_by_seed[seed]
        c.write_json(folder / 'support_membership.json', support_membership(data, supports))
        results = {}
        for modality in ('visual', 'fused') if use_metadata else ('visual',):
            for strategy in STRATEGIES:
                name = f'{modality}_{strategy}'; dest = folder / name
                model = train(data, views, args, seed, modality, strategy, dest)
                original = encode(data, data.x, model, args.batch_size)
                pooled = encode(data, views.pooled, model, args.batch_size)
                for key in original: pooled[key][data.n:] = original[key][data.n:]
                for gallery, outputs in [('original_gallery', original), ('pooled_gallery', pooled)]:
                    target = dest / gallery; target.mkdir()
                    np.savez_compressed(target / 'occurrence_embeddings.npz', **{k:v.cpu().numpy() for k,v in outputs.items()}, rows=np.arange(len(data.rows)))
                    arm = f'{name}_{gallery}'
                    results[arm] = h.evaluate_sets(data, outputs['combined'], None, supports, counts, common, target)
                    print(f'{seed} {arm}: ' + ', '.join(f'{k} MRR={v["all_classes"]["mrr"]:.4f}' for k,v in results[arm].items()), flush=True)
        runs.append(results)
    aggregate = h.hierarchy_aggregate(runs)
    c.write_json(args.output / 'summary.json', {'status': 'DEVELOPMENT_VALIDATION_ONLY', 'seeds': args.seeds, 'per_seed': runs, 'aggregate': aggregate, 'primary_gallery': 'original_gallery', 'secondary_gallery': 'pooled_gallery', 'note': 'New matched baselines; not a direct replication of the previous single-forward training schedule.'})
    with (args.output / 'summary.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['method','support','cohort','queries','classes_with_requested_support',*METRICS])
        for method, budgets in aggregate.items():
            for k, cohorts in budgets.items():
                for cohort, result in cohorts.items():
                    if result is not None:
                        first = runs[0][method][k]
                        writer.writerow([method,k,cohort,first[cohort]['queries'],first['classes_with_requested_support'],*[result[m]['mean'] for m in METRICS]])
    print('Augmentation training summary:', args.output / 'summary.csv', flush=True)
    return aggregate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'augmentation', 'hierarchy', 'output'): p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--device', default='auto'); p.add_argument('--epochs', type=int, default=40); p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--embedding-dimension', type=int, default=256); p.add_argument('--lr', type=float, default=.001); p.add_argument('--metadata-dropout', type=float, default=.15); p.add_argument('--consistency-weight', type=float, default=.5)
    p.add_argument('--support-counts', type=int, nargs='+', default=[1,3,5,10]); p.add_argument('--seeds', type=int, nargs='+', default=[17,42,73])
    args = p.parse_args(); args.dataset = None
    if min(args.epochs, args.batch_size, args.embedding_dimension, *args.support_counts) < 1 or not 0 <= args.metadata_dropout < 1 or not np.isfinite(args.lr) or args.lr <= 0 or not np.isfinite(args.consistency_weight) or args.consistency_weight < 0 or len(set(args.seeds)) != len(args.seeds): p.error('Invalid training settings')
    data = c.load(args); views = CachedViews(data, args.augmentation); run(data, views, args)


if __name__ == '__main__': main()
