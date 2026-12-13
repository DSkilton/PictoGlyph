"""Compare reference-only multiple symbol prototypes using frozen consistency embeddings."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import pg_research_common as c
from . import pg_symbol_sets as h
from . import pg_image_augmentation as a
from . import pg_augmentation_training as t

METHODS = ('single', 'style', 'shuffled_style', 'visual_cluster', 'fused_cluster')
MODALITIES = ('visual', 'fused')
GALLERIES = ('original_gallery', 'pooled_gallery')
COHORTS = ('all_classes', 'common_cohort_full_gallery', 'common_cohort_fixed_gallery')


def style_groups(data, rows):
    groups = defaultdict(list)
    for i in rows:
        if not 0 <= i < data.n or data.rows[i]['partition'] != 'reference':
            raise ValueError('Non-reference prototype member')
        style = data.rows[i].get('style', '')
        key = str(style).strip() if c.present(style) else None
        groups[key].append(i)
    return [(key, members) for key, members in sorted(groups.items(), key=lambda x: (x[0] is None, x[0] or ''))]


def unit(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms < 1e-8).any():
        raise ValueError('Invalid prototype centroid')
    return x / norms


def cluster_groups(rows, vectors, k):
    if not 1 <= k <= len(rows) or len(set(rows)) != len(rows):
        raise ValueError('Invalid clustering membership or budget')
    matrix = unit(np.asarray(vectors, dtype=np.float64))
    groups = [[i] for i in range(len(rows))]
    sums = [x.copy() for x in matrix]
    while len(groups) > k:
        centroids = unit(np.stack(sums))
        scores = centroids @ centroids.T
        scores[np.tril_indices(len(groups))] = -np.inf
        i, j = np.unravel_index(np.argmax(scores), scores.shape)
        groups[i] += groups[j]; sums[i] += sums[j]
        del groups[j]; del sums[j]
    return [[rows[i] for i in group] for group in groups]


def assignments(data, supports, count, visual, fused, seed):
    output = {name: [] for name in METHODS}
    labels = data.labels
    for label in range(len(data.classes)):
        rows = supports[label][:count]
        if not rows or len(set(rows)) != len(rows) or any(not 0 <= i < data.n or labels[i] != data.classes[label] for i in rows):
            raise ValueError('Invalid support membership')
        if len({data.rows[i]['document_component'] for i in rows}) != len(rows):
            raise ValueError('Repeated document component in support')
        styles = style_groups(data, rows)
        k = len(styles)
        output['single'].append((label, None, rows))
        rng = np.random.default_rng(np.random.SeedSequence([seed, count, label, 8201]))
        shuffled = rng.permutation(rows).tolist(); offset = 0
        for style, members in styles:
            output['style'].append((label, style, members))
            output['shuffled_style'].append((label, style, shuffled[offset:offset+len(members)]))
            offset += len(members)
        for method, matrix in [('visual_cluster', visual), ('fused_cluster', fused)]:
            for members in cluster_groups(rows, matrix[rows], k):
                output[method].append((label, None, members))
    return output


def load_vectors(data, path):
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z['rows'], np.arange(len(data.rows))):
            raise ValueError(f'Embedding row index mismatch: {path}')
        vectors = z['combined']
    if vectors.ndim != 2 or vectors.shape[0] != len(data.rows) or vectors.shape[1] < 1 or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-5, rtol=2e-5):
        raise ValueError(f'Invalid occurrence vectors: {path}')
    return vectors.astype(np.float32, copy=False)


def verify_inputs(data, directory, seeds, counts):
    config = json.loads((directory / 'configuration.json').read_text())
    summary = json.loads((directory / 'summary.json').read_text())
    if config['status'] != 'DEVELOPMENT_VALIDATION_ONLY' or summary['status'] != 'DEVELOPMENT_VALIDATION_ONLY' or not config['metadata_arms_enabled']:
        raise ValueError('Expected completed visual and fused augmentation training run')
    if config['original_matrix_sha256'] != a.matrix_hash(data.x) or config['metadata_matrix_sha256'] != a.matrix_hash(data.m):
        raise ValueError('Original or metadata matrix mismatch')
    if t.jsonl(directory / 'occurrence_index.jsonl') != [{'row': i, 'source_record': row} for i, row in enumerate(data.rows)]:
        raise ValueError('Occurrence identity or metadata mismatch')
    if any(row['partition'] != ('reference' if i < data.n else 'validation') for i, row in enumerate(data.rows)):
        raise ValueError('Unexpected partition')
    if not set(seeds) <= set(summary['seeds']) or not set(counts) <= set(config['arguments']['support_counts']):
        raise ValueError('Requested seeds or support counts not in training run')
    groups = h.all_reference_groups(data)
    supports = {}; matrices = {}; hashes = {}
    for seed in seeds:
        root = directory / f'seed-{seed}'
        supports[seed] = h.nested_supports(groups, seed)
        support_path = root / 'support_membership.json'
        if json.loads(support_path.read_text()) != t.support_membership(data, supports[seed]):
            raise ValueError('Saved support membership mismatch')
        hashes[str(support_path.relative_to(directory))] = c.sha(support_path)
        for modality in MODALITIES:
            for gallery in GALLERIES:
                path = root / f'{modality}_consistency' / gallery / 'occurrence_embeddings.npz'
                matrices[seed, modality, gallery] = load_vectors(data, path)
                hashes[str(path.relative_to(directory))] = c.sha(path)
            if not np.array_equal(matrices[seed, modality, GALLERIES[0]][data.n:], matrices[seed, modality, GALLERIES[1]][data.n:]):
                raise ValueError('Original and pooled validation embeddings differ')
    for name in ('configuration.json', 'summary.json', 'occurrence_index.jsonl'):
        hashes[name] = c.sha(directory / name)
    return supports, matrices, summary, hashes


@torch.no_grad()
def score_groups(data, vectors, groups):
    labels = [label for label, _, _ in groups]
    ids = [i for _, _, rows in groups for i in rows]
    if len(set(ids)) != len(ids) or any(not 0 <= i < data.n for i in ids):
        raise ValueError('Repeated or non-reference prototype members')
    index = data.subset([j for j, (_, _, rows) in enumerate(groups) for _ in rows])
    weight = 1. / torch.bincount(index, minlength=len(groups))[index].to(vectors.dtype)
    pooled = vectors.new_zeros((len(groups), vectors.shape[1])).index_add_(0, index, vectors[data.subset(ids)] * weight[:, None])
    if not torch.isfinite(pooled).all() or (pooled.norm(dim=1) < 1e-8).any():
        raise ValueError('Invalid prototype centroid')
    prototypes = F.normalize(pooled, dim=1)
    query = F.normalize(vectors[data.n:], dim=1)
    similarity = query @ prototypes.T
    class_scores = similarity.new_full((len(query), len(data.classes)), -torch.inf)
    class_scores.scatter_reduce_(1, data.subset(labels)[None, :].expand(len(query), -1), similarity, reduce='amax', include_self=True)
    if not torch.isfinite(class_scores).all():
        raise ValueError('Missing class prototype or invalid score')
    return class_scores, prototypes


def evaluate(data, scores, common):
    classes = list(range(len(data.classes)))
    target = data.y[data.n:]; labels = data.labels[data.n:]
    indices = np.flatnonzero(np.isin(target.cpu().numpy(), common)); ids = data.subset(indices)
    result = {'all_classes': h.conservative_metrics(scores, target, classes, labels), 'common_cohort_full_gallery': None, 'common_cohort_fixed_gallery': None}
    if len(indices):
        result['common_cohort_full_gallery'] = h.conservative_metrics(scores[ids], target[ids], classes, np.asarray(labels)[indices])
        result['common_cohort_fixed_gallery'] = h.conservative_metrics(scores[ids][:, data.subset(common)], target[ids], common, np.asarray(labels)[indices])
    return result


def verify_baseline(result, previous, seed, modality, gallery, count):
    arm = f'{modality}_consistency_{gallery}'
    expected = previous['per_seed'][previous['seeds'].index(seed)][arm][str(count)]
    for cohort in COHORTS:
        actual, saved = result[cohort], expected[cohort]
        if actual is None and saved is None:
            continue
        if actual is None or saved is None or actual['queries'] != saved['queries'] or any(abs(actual[m] - saved[m]) > 1e-6 for m in t.METRICS):
            raise ValueError(f'Single prototype baseline differs: seed={seed}, {arm}, support={count}, {cohort}. Check device and input files.')


def write_prototypes(folder, data, groups, vectors):
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder / 'symbol_embeddings.npz', vectors=vectors.cpu().numpy(), prototype_class=np.asarray([label for label, _, _ in groups]), classes=np.asarray(data.classes))
    records = [{'prototype_row': j, 'symbol': data.classes[label], 'group_style': style, 'members': [{'row': i, 'sha256': data.rows[i]['sha256'], 'document_component': data.rows[i]['document_component'], 'source_document': data.rows[i]['source_document'], 'metadata': {k: data.rows[i].get(k) for k in c.METADATA_FIELDS}, 'weight': 1 / len(rows)} for i in rows]} for j, (label, style, rows) in enumerate(groups)]
    with (folder / 'prototype_membership.jsonl').open('w', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')


def run(data, args):
    counts = sorted(set(args.support_counts))
    if not counts or min(counts) < 1 or not args.seeds or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Invalid support counts or seeds')
    supports, matrices, previous, hashes = verify_inputs(data, args.training, args.seeds, counts)
    common_names = json.loads((args.training / 'configuration.json').read_text())['common_cohort_classes']
    common = [i for i, name in enumerate(data.classes) if name in common_names]
    args.output.mkdir(parents=True, exist_ok=False)
    c.write_json(args.output / 'configuration.json', {'status': 'DEVELOPMENT_VALIDATION_ONLY', 'training': str(args.training), 'input_sha256': hashes, 'implementation_sha256': c.sha(__file__), 'cache': data.info, 'seeds': args.seeds, 'support_counts': counts, 'common_cohort_classes': common_names, 'prototype_budget': 'one per distinct observed style plus a separate missing-style group; same count per class for all multi-prototype methods', 'clustering': 'deterministic greedy agglomeration by maximum cosine similarity of normalised centroids; no validation inputs', 'shuffled_control': 'within-symbol permutation of grouping assignments, preserving group sizes; does not shuffle encoder input metadata or retrain encoders', 'class_score': 'maximum cosine over class prototypes; conservative ties; all classes remain candidates', 'limitations': ['Reference document components are not independently verified artefacts.', 'Writing style is not rich historical metadata.', 'Multiple prototypes have more scoring opportunities than single prototypes; matched-count controls compare grouping strategies.', 'All results are development validation; no test data.', 'The common cohort is inherited from the training run.']})
    runs = []; audit = []
    for seed in args.seeds:
        result = {}
        for gallery in GALLERIES:
            visual, fused = (matrices[seed, modality, gallery] for modality in MODALITIES)
            for count in counts:
                grouped = assignments(data, supports[seed], count, visual[:data.n], fused[:data.n], seed)
                budget = Counter(label for label, _, _ in grouped['style'])
                for method in METHODS[1:]:
                    if Counter(label for label, _, _ in grouped[method]) != budget:
                        raise ValueError('Unmatched prototype budget')
                for method, members in grouped.items():
                    expected = sorted(i for rows in supports[seed].values() for i in rows[:count])
                    if sorted(i for _, _, rows in members for i in rows) != expected:
                        raise ValueError('Unmatched support members')
                audit.append({'seed': seed, 'gallery': gallery, 'support': count, 'reference_occurrences': sum(len(rows[:count]) for rows in supports[seed].values()), 'multi_prototypes': sum(budget.values()), 'classes_with_multiple_prototypes': sum(v > 1 for v in budget.values()), 'prototype_count_histogram': dict(Counter(str(v) for v in budget.values()))})
                for modality, matrix in [('visual', visual), ('fused', fused)]:
                    vectors = torch.from_numpy(matrix).to(data.device)
                    for method, members in grouped.items():
                        scores, prototypes = score_groups(data, vectors, members)
                        metrics = evaluate(data, scores, common)
                        if method == 'single':
                            verify_baseline(metrics, previous, seed, modality, gallery, count)
                        metrics['classes_with_requested_support'] = sum(len(rows) >= count for rows in supports[seed].values())
                        metrics['prototype_count'] = len(members)
                        arm = f'{modality}_{gallery}_{method}'
                        folder = args.output / f'seed-{seed}' / arm / f'support-{count}'
                        write_prototypes(folder, data, members, prototypes)
                        c.write_json(folder / 'metrics.json', metrics)
                        result.setdefault(arm, {})[str(count)] = metrics
                        print(f'{seed} {arm} support={count} prototypes={len(members)} MRR={metrics["all_classes"]["mrr"]:.4f}', flush=True)
        runs.append(result)
    aggregate = h.hierarchy_aggregate(runs)
    c.write_json(args.output / 'prototype_budget_audit.json', audit)
    c.write_json(args.output / 'summary.json', {'status': 'DEVELOPMENT_VALIDATION_ONLY', 'seeds': args.seeds, 'per_seed': runs, 'aggregate': aggregate, 'baseline_reproduced': True})
    with (args.output / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream); writer.writerow(['method', 'support', 'cohort', 'queries', 'classes_with_requested_support', 'mean_prototypes', *t.METRICS, 'mrr_std', 'mrr_delta_vs_single', 'mrr_delta_vs_shuffled_style'])
        for arm, budgets in aggregate.items():
            prefix, method = next((arm[:-len(name)-1], name) for name in sorted(METHODS, key=len, reverse=True) if arm.endswith('_'+name))
            for count, cohorts in budgets.items():
                for cohort, values in cohorts.items():
                    if values is None:
                        continue
                    single = aggregate[prefix+'_single'][count][cohort]['mrr']['mean']
                    shuffled = aggregate[prefix+'_shuffled_style'][count][cohort]['mrr']['mean']
                    first = runs[0][arm][count]
                    writer.writerow([arm, count, cohort, first[cohort]['queries'], first['classes_with_requested_support'], np.mean([r[arm][count]['prototype_count'] for r in runs]), *[values[m]['mean'] for m in t.METRICS], values['mrr']['std'], values['mrr']['mean']-single, values['mrr']['mean']-shuffled])
    print('Multiple prototype summary:', args.output / 'summary.csv', flush=True)
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'training', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--support-counts', nargs='+', type=int, default=[1, 3, 5, 10])
    parser.add_argument('--seeds', nargs='+', type=int, default=[17, 42, 73])
    args = parser.parse_args(); args.dataset = None
    run(c.load(args), args)


if __name__ == '__main__':
    main()
