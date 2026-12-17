from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from threadpoolctl import threadpool_limits

from pictoglyphml.evaluation.common_retrieval import prepare_vectors
from pictoglyphml.training.context_research.analysis import SUCCESS, completed_run, read_rows, snapshot, write_csv
from pictoglyphml.evaluation.context_reranking import MODES, SEED, WEIGHT, document_context, exact_rank, group_scores
from pictoglyphml.training.extended.data import load_context
from pictoglyphml.training.extended.metrics import classification
from pictoglyphml.training.queue.configuration import QueueConfiguration
from pictoglyphml.training.queue.integrity import digest
from pictoglyphml.evaluation.robustness_benchmark import CheckpointAdapter, damage, select_rows

FRACTIONS = (0., .1, .2, .3, .5)
GATE_STEPS = 120
GATE_LR = .03
GATE_REGULARISATION = .01
PRIOR_STRENGTH = 2.
DEFAULT_MODELS = ('ancient-cnn', 'hiragana-specialist-cnn', 'hiragana-specialist-consistency', 'hiragana-hybrid', 'hiragana-hybrid-contrastive')


def metadata_probabilities(reference, query, labels, train, validation, classes):
    matrix, rg, qg, _ = group_scores(train, validation, 'context', SEED)
    counts = torch.zeros(len(rg), classes)
    indices = torch.tensor([rg[r['group']] for r in reference])
    counts.view(-1).scatter_add_(0, indices * classes + labels, torch.ones(len(labels)))
    weighted = torch.exp(PRIOR_STRENGTH * matrix) @ counts + 1.
    weighted /= weighted.sum(1, keepdim=True)
    return weighted[torch.tensor([qg[r['group']] for r in query])]


def observable_quality(images):
    gray = images.mean(1)
    return torch.stack((gray.mean((1, 2)), gray.std((1, 2), unbiased=False), (gray < .5).float().mean((1, 2)), (gray[:, 1:] - gray[:, :-1]).abs().mean((1, 2)), (gray[:, :, 1:] - gray[:, :, :-1]).abs().mean((1, 2))), dim=1)


def gate_features(probabilities, quality):
    top = probabilities.topk(2, dim=2).values
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(2)
    return torch.cat((quality, top[:, :, 0], top[:, :, 0] - top[:, :, 1], entropy), dim=1)


def fit_gate(probabilities, quality, targets, groups, train_indices, val_indices):
    if set(train_indices.tolist()) & set(val_indices.tolist()) or {groups[i] for i in train_indices.tolist()} & {groups[i] for i in val_indices.tolist()}:
        raise ValueError('Gate fitting and evaluation documents must be disjoint')
    if not len(train_indices) or not len(val_indices) or (targets[train_indices] < 0).any():
        raise ValueError('Gate needs supported fit and evaluation samples')
    features = gate_features(probabilities, quality)
    fit = features[train_indices]
    mean, scale = fit.mean(0), fit.std(0, unbiased=False).clamp_min(1e-4)
    fit = ((fit - mean) / scale).clamp(-10, 10)
    evaluate = ((features[val_indices] - mean) / scale).clamp(-10, 10)
    gate = nn.Linear(fit.shape[1], probabilities.shape[1])
    nn.init.zeros_(gate.weight)
    nn.init.zeros_(gate.bias)
    optimiser = torch.optim.Adam(gate.parameters(), lr=GATE_LR)
    true_probs = probabilities[train_indices].gather(2, targets[train_indices, None, None].expand(-1, probabilities.shape[1], 1)).squeeze(2)
    counts = defaultdict(int)
    for i in train_indices.tolist():
        counts[groups[i]] += 1
    sample_weights = torch.tensor([1. / counts[groups[i]] for i in train_indices.tolist()])
    sample_weights /= sample_weights.sum()
    for _ in range(GATE_STEPS):
        optimiser.zero_grad()
        weights = gate(fit).softmax(1)
        nll = -(weights * true_probs).sum(1).clamp_min(1e-12).log()
        loss = (nll * sample_weights).sum() + GATE_REGULARISATION * gate.weight.square().mean()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        weights = gate(evaluate).softmax(1)
    return weights, {'feature_mean': mean.tolist(), 'feature_scale': scale.tolist(), 'weight': gate.weight.detach().tolist(), 'bias': gate.bias.detach().tolist(), 'fit_groups': sorted(counts)}


def crossfit(probabilities, quality, targets, groups):
    if len(set(groups)) < 3 or (targets < 0).any() or len(groups) != len(targets) or not torch.isfinite(probabilities).all() or probabilities.shape[2] < 2:
        raise ValueError('Expected at least three documents, supported targets and finite class probabilities')
    result = torch.empty(probabilities.shape[:2])
    fixed = torch.empty(len(targets), dtype=torch.long)
    folds = []
    for group in sorted(set(groups)):
        tr = torch.tensor([i for i, g in enumerate(groups) if g != group])
        va = torch.tensor([i for i, g in enumerate(groups) if g == group])
        result[va], state = fit_gate(probabilities, quality, targets, groups, tr, va)
        correctness = probabilities[tr].argmax(2).eq(targets[tr, None]).float()
        fixed[va] = correctness.mean(0).argmax()
        folds.append({'held_out_group': group, 'fit_rows': len(tr), 'evaluation_rows': len(va), 'fixed_expert_index': int(fixed[va[0]]), **state})
    return result, fixed, folds


def predictions(probabilities, weights, fixed):
    row = torch.arange(len(probabilities))
    confidence = probabilities.max(2).values.argmax(1)
    return {'uniform': probabilities.mean(1), 'confidence_router': probabilities[row, confidence], 'fold_best_fixed': probabilities[row, fixed], 'soft_gate': (probabilities * weights[:, :, None]).sum(1), 'hard_gate': probabilities[row, weights.argmax(1)]}


def measure(scores, targets):
    metrics, _ = classification(scores.clamp_min(1e-12).log(), targets, scores.shape[1])
    return {k: metrics[k] for k in ('accuracy', 'balanced_accuracy', 'macro_f1', 'val_loss', 'supported', 'total')}


def rank_summary(ranks):
    return {'queries': len(ranks), 'top_1': sum(r == 1 for r in ranks)/len(ranks), 'top_5': sum(0 < r <= 5 for r in ranks)/len(ranks), 'mrr': sum(1/r for r in ranks if r)/len(ranks)}


def run(config, output, names, context_path, threads, per_class, batch, fractions):
    if len(set(names)) != len(names) or len(names) < 2 or threads < 1 or batch < 1 or per_class < 1 or not fractions or tuple(sorted(set(fractions))) != tuple(fractions) or fractions[0] != 0 or fractions[-1] > 1:
        raise ValueError('Invalid experts, sample cap, threads or damage levels')
    jobs = {j['id']: j for j in snapshot(config)}
    items = []
    for name in names:
        job = jobs.get(name)
        if not job or job['status'] not in SUCCESS or job['trainer'] not in {'visual', 'specialist'}:
            raise ValueError(f'Completed visual expert required: {name}')
        items.append((job, completed_run(config, job)))
    if len({r['summary']['release_sha256'] for _, r in items}) != 1 or len({(r['settings']['size'], r['settings']['variant']) for _, r in items}) != 1:
        raise ValueError('Matched release and preprocessing required')
    rows = read_rows(items[0][1]['manifest'])
    selected = select_rows(rows, per_class, SEED)
    context_hash = digest(context_path)
    context = load_context(context_path, rows)
    reference, query, ref, _, ref_labels, _ = prepare_vectors(items[0][1], rows)
    train, validation = document_context(reference, context), document_context(query, context)
    class_names = sorted({r['label'] for r in reference})
    classes = {label: i for i, label in enumerate(class_names)}
    targets = torch.tensor([classes.get(r['label'], -1) for r in selected])
    if (targets < 0).any():
        raise ValueError('Unsupported validation class; this gate requires a closed-set cohort')
    torch.set_num_threads(threads)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output/'validation-sample.csv', selected)
    ids = [r['id'] for r in selected]
    groups = [r['group'] for r in selected]
    meta = metadata_probabilities(reference, selected, ref_labels, train, validation, len(classes))
    availability = torch.tensor([[float(bool(validation[g][0])), float(bool(validation[g][1])), float(validation[g][2] is not None)] for g in groups])
    scores_by_model, quality_by_fraction, ranks_rows, rank_metrics = [], [], [], []
    with threadpool_limits(limits=threads):
        for m, (job, item) in enumerate(items):
            adapter = CheckpointAdapter(config, job, item, rows)
            images = adapter.load_images(selected)
            model_probs = []
            for fraction in fractions:
                start = time.monotonic()
                probs, vectors, qualities = [], [], []
                for i in range(0, len(ids), batch):
                    x = damage(images[i:i+batch], ids[i:i+batch], fraction, SEED)
                    logits, embedding = adapter.forward(x)
                    probs.append(logits.softmax(1))
                    if m == 0:
                        vectors.append(embedding)
                        qualities.append(observable_quality(x))
                model_probs.append(torch.cat(probs))
                if m == 0:
                    quality_by_fraction.append(torch.cat((torch.cat(qualities), availability), dim=1))
                    embedding = torch.cat(vectors)
                    for mode in MODES:
                        matrix, rg, qg, _ = group_scores(train, validation, mode, SEED)
                        ranks, nearest = exact_rank(ref, embedding, ref_labels, targets, torch.tensor([rg[r['group']] for r in reference]), torch.tensor([qg[g] for g in groups]), matrix, 0. if mode == 'visual' else WEIGHT)
                        ranks_rows.extend({'fraction': fraction, 'mode': mode, 'id': r['id'], 'group': r['group'], 'label': r['label'], 'rank': rank, 'nearest_id': reference[n]['id']} for r, rank, n in zip(selected, ranks, nearest))
                        record = {'model': names[0], 'fraction': fraction, 'mode': mode, **rank_summary(ranks)}
                        rank_metrics.append(record)
                        print(json.dumps(record), flush=True)
                print(json.dumps({'expert': job['id'], 'fraction': fraction, 'seconds': time.monotonic()-start}), flush=True)
            scores_by_model.append(torch.cat(model_probs))
            del images, adapter
        visual = torch.stack(scores_by_model, dim=1)
        quality = torch.cat(quality_by_fraction)
        repeated_targets = targets.repeat(len(fractions))
        repeated_groups = groups * len(fractions)
        summaries, by_document, detail, fold_records, weight_rows, routing = [], [], [], [], [], []
        for suite, expert_names, probs in [('visual', names, visual), ('with_metadata', [*names, 'metadata_prior'], torch.cat((visual, meta.repeat(len(fractions), 1)[:, None, :]), dim=1))]:
            weights, fixed, folds = crossfit(probs, quality[:, :5] if suite == 'visual' else quality, repeated_targets, repeated_groups)
            fold_records.extend({'suite': suite, **f} for f in folds)
            methods = {name: probs[:, j] for j, name in enumerate(expert_names)}
            methods.update(predictions(probs, weights, fixed))
            for fi, fraction in enumerate(fractions):
                idx = torch.arange(fi*len(ids), (fi+1)*len(ids))
                oracle = probs[idx].argmax(2).eq(targets[:, None]).any(1).float().mean().item()
                for method, pred in methods.items():
                    score = pred[idx]
                    summaries.append({'suite': suite, 'fraction': fraction, 'method': method, **measure(score, targets), 'oracle_accuracy': oracle})
                    for group in sorted(set(groups)):
                        mask = torch.tensor([g == group for g in groups])
                        by_document.append({'suite': suite, 'fraction': fraction, 'method': method, 'group': group, **measure(score[mask], targets[mask])})
                    detail.extend({'suite': suite, 'fraction': fraction, 'method': method, 'id': r['id'], 'group': r['group'], 'label': r['label'], 'predicted': class_names[p], 'correct': p == int(y)} for r, p, y in zip(selected, score.argmax(1).tolist(), targets))
                for i, row in zip(idx.tolist(), selected):
                    routing.append({'suite': suite, 'fraction': fraction, 'id': row['id'], 'group': row['group'], 'selected_expert': expert_names[int(weights[i].argmax())], **{f'weight_{name}': float(weights[i, j]) for j, name in enumerate(expert_names)}})
                for j, name in enumerate(expert_names):
                    weight_rows.append({'suite': suite, 'fraction': fraction, 'expert': name, 'mean_weight': float(weights[idx, j].mean()), 'hard_selection_rate': float(weights[idx].argmax(1).eq(j).float().mean())})
                print(json.dumps({'suite': suite, 'fraction': fraction, 'soft_gate_accuracy': measure(methods['soft_gate'][idx], targets)['accuracy'], 'oracle_accuracy': oracle}), flush=True)
    for _, item in items:
        if digest(item['folder']/'best.pt') != item['summary']['checkpoint_sha256'] or digest(item['vector_path']) != item['summary']['vectors_sha256'] or digest(item['manifest']) != item['summary']['release_sha256']:
            raise ValueError('Frozen evidence changed during experiment')
    if digest(context_path) != context_hash:
        raise ValueError('Context changed during experiment')
    baseline = {r['fraction']: r for r in rank_metrics if r['mode'] == 'visual'}
    for row in rank_metrics:
        for metric in ('top_1', 'top_5', 'mrr'):
            row[f'delta_{metric}'] = row[metric] - baseline[row['fraction']][metric]
    grouped_ranks = defaultdict(list)
    for row in ranks_rows:
        grouped_ranks[(row['fraction'], row['mode'], row['group'])].append(row['rank'])
    context_documents = [{'fraction': f, 'mode': m, 'group': g, **rank_summary(values)} for (f, m, g), values in sorted(grouped_ranks.items())]
    for filename, records in [('damage-context.csv', rank_metrics), ('damage-context-by-document.csv', context_documents), ('damage-context-ranks.csv', ranks_rows), ('gate-comparison.csv', summaries), ('gate-by-document.csv', by_document), ('gate-predictions.csv', detail), ('gate-weights.csv', weight_rows), ('gate-routing.csv', routing)]:
        write_csv(output/filename, records)
    (output/'gate-folds.json').write_text(json.dumps(fold_records, indent=2), encoding='utf-8')
    (output/'report.json').write_text(json.dumps({'status': 'COMPLETE', 'experts': [item['summary'] for _, item in items], 'context_sha256': context_hash, 'sample_sha256': digest(output/'validation-sample.csv'), 'sample_count': len(selected), 'per_class': per_class, 'seed': SEED, 'fractions': list(fractions), 'threads': threads, 'test_evaluated': False, 'context_weight': WEIGHT, 'metadata_prior_strength': PRIOR_STRENGTH, 'gate_steps': GATE_STEPS, 'gate_lr': GATE_LR, 'gate_regularisation': GATE_REGULARISATION, 'protocol': 'Exploratory leave-one-validation-document-out gate; base experts already selected on validation, not independent final evaluation. All variants of each document stay in one fold. Gate inputs: observable grayscale statistics, metadata availability and expert softmax confidence/margin/entropy; no true damage percentage, label or document ID at inference. Metadata expert is smoothed context-weighted training class frequency, not a trained neural expert. Softmax inputs not calibrated. All experts executed; hard gating does not save compute. Exact image-reference retrieval on first expert only; gate metrics are class prediction, not retrieval MRR.'}, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Damage and experts report: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='CPU-only damage/context and frozen-expert gate evaluation')
    parser.add_argument('--models', nargs='+', default=DEFAULT_MODELS)
    parser.add_argument('--context', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--per-class', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--fractions', type=float, nargs='+', default=FRACTIONS)
    args = parser.parse_args()
    run(QueueConfiguration.defaults(), args.output, args.models, args.context, args.threads, args.per_class, args.batch_size, args.fractions)


if __name__ == '__main__':
    main()
