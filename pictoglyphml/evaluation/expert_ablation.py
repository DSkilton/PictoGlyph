from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from pictoglyphml.evaluation import damage_experts as base
from pictoglyphml.training.queue.configuration import QueueConfiguration
from pictoglyphml.training.queue.integrity import digest

CACHE_VERSION = 1
METADATA = 'metadata_prior'
STRATEGIES = ('leave-one-out', 'pairs', 'all')


def subsets(count, strategy):
    if count < 2 or strategy not in STRATEGIES:
        raise ValueError('At least two experts and a valid strategy are required')
    indices = tuple(range(count))
    sizes = {1, count - 1, count}
    if strategy == 'pairs':
        sizes.add(2)
    if strategy == 'all':
        sizes = set(range(1, count + 1))
    return [indices] + [c for size in sorted(sizes) for c in itertools.combinations(indices, size) if c != indices]


def build_cache(config, names, context_path, per_class, batch, fractions, prior_report=None):
    if len(names) < 2 or len(set(names)) != len(names) or METADATA in names or per_class < 1 or batch < 1:
        raise ValueError('Invalid experts or sampling configuration')
    if not fractions or tuple(sorted(set(fractions))) != tuple(fractions) or fractions[0] != 0 or fractions[-1] > 1:
        raise ValueError('Invalid damage levels')
    jobs = {j['id']: j for j in base.snapshot(config)}
    items = []
    for name in names:
        job = jobs.get(name)
        if not job or job['status'] not in base.SUCCESS or job['trainer'] not in {'visual', 'specialist'}:
            raise ValueError(f'Completed visual expert required: {name}')
        items.append((job, base.completed_run(config, job)))
    if len({r['summary']['release_sha256'] for _, r in items}) != 1 or len({(r['settings']['size'], r['settings']['variant']) for _, r in items}) != 1:
        raise ValueError('Matched release and preprocessing required')
    rows = base.read_rows(items[0][1]['manifest'])
    selected = base.select_rows(rows, per_class, base.SEED)
    reference = [r for r in rows if r['partition'] == 'train']
    query = [r for r in rows if r['partition'] == 'validation']
    if {r['group'] for r in reference} & {r['group'] for r in query}:
        raise ValueError('Train and validation documents overlap')
    classes = sorted({r['label'] for r in reference})
    label_map = {label: i for i, label in enumerate(classes)}
    targets = torch.tensor([label_map.get(r['label'], -1) for r in selected])
    if (targets < 0).any():
        raise ValueError('Unsupported validation class')
    context_hash = digest(context_path)
    if prior_report is not None:
        report = json.loads((prior_report/'report.json').read_text())
        sample_path = prior_report/'validation-sample.csv'
        sample = base.read_rows(sample_path)
        if report['status'] != 'COMPLETE' or report['test_evaluated'] is not False or digest(sample_path) != report['sample_sha256'] or sample != selected or report['context_sha256'] != context_hash or report['seed'] != base.SEED or report['fractions'] != list(fractions):
            raise ValueError('Prior report sample, context or damage protocol mismatch')
        previous = {r['job_id']: r for r in report['experts']}
        for _, item in items:
            summary = item['summary']
            if summary['job_id'] in previous and any(summary[key] != previous[summary['job_id']][key] for key in ('checkpoint_sha256', 'release_sha256')):
                raise ValueError('Prior expert evidence mismatch')
    context = base.load_context(context_path, rows)
    train, validation = base.document_context(reference, context), base.document_context(query, context)
    ids = [r['id'] for r in selected]
    groups = [r['group'] for r in selected]
    labels = torch.tensor([label_map[r['label']] for r in reference])
    meta = base.metadata_probabilities(reference, selected, labels, train, validation, len(classes))
    availability = torch.tensor([[float(bool(validation[g][0])), float(bool(validation[g][1])), float(validation[g][2] is not None)] for g in groups])
    probabilities, qualities = [], []
    for model_index, (job, item) in enumerate(items):
        start = time.monotonic()
        adapter = base.CheckpointAdapter(config, job, item, rows)
        images = adapter.load_images(selected)
        outputs = []
        for fraction in fractions:
            scores, quality = [], []
            for offset in range(0, len(ids), batch):
                x = base.damage(images[offset:offset+batch], ids[offset:offset+batch], fraction, base.SEED)
                logits, _ = adapter.forward(x)
                scores.append(logits.softmax(1))
                if model_index == 0:
                    quality.append(base.observable_quality(x))
            outputs.append(torch.cat(scores))
            if model_index == 0:
                qualities.append(torch.cat((torch.cat(quality), availability), dim=1))
        probabilities.append(torch.cat(outputs))
        del images, adapter
        print(json.dumps({'cached_expert': job['id'], 'seconds': time.monotonic()-start}), flush=True)
    for _, item in items:
        summary = item['summary']
        if digest(item['folder']/'best.pt') != summary['checkpoint_sha256'] or digest(item['manifest']) != summary['release_sha256'] or digest(item['vector_path']) != summary['vectors_sha256']:
            raise ValueError('Frozen evidence changed')
    if digest(context_path) != context_hash:
        raise ValueError('Context changed')
    return {'version': CACHE_VERSION, 'names': [*names, METADATA], 'classes': classes, 'ids': ids, 'groups': groups, 'fractions': list(fractions), 'targets': targets, 'probabilities': torch.cat((torch.stack(probabilities, dim=1), meta.repeat(len(fractions), 1)[:, None, :]), dim=1), 'quality': torch.cat(qualities), 'context_sha256': context_hash, 'experts': [item['summary'] for _, item in items], 'seed': base.SEED, 'per_class': per_class, 'test_evaluated': False, 'prior_report': str(prior_report) if prior_report else None}


def validate_cache(cache):
    names, classes, ids, groups, fractions = (cache[k] for k in ('names', 'classes', 'ids', 'groups', 'fractions'))
    targets, probs, quality = (cache[k] for k in ('targets', 'probabilities', 'quality'))
    n = len(ids)
    if cache['version'] != CACHE_VERSION or cache['test_evaluated'] is not False or not n or len(set(ids)) != n or len(groups) != n or len(set(groups)) < 3 or len(set(names)) != len(names) or names[-1] != METADATA or len(set(classes)) != len(classes) or len(classes) < 2:
        raise ValueError('Invalid cache identity or scope')
    if not fractions or tuple(sorted(set(fractions))) != tuple(fractions) or fractions[0] != 0 or fractions[-1] > 1:
        raise ValueError('Invalid cached damage levels')
    if targets.shape != (n,) or targets.dtype != torch.long or (targets < 0).any() or (targets >= len(classes)).any() or probs.shape != (n*len(fractions), len(names), len(classes)) or quality.shape != (n*len(fractions), 8):
        raise ValueError('Invalid cached tensor dimensions')
    if not torch.isfinite(probs).all() or not torch.isfinite(quality).all() or (probs < 0).any() or not torch.allclose(probs.sum(2), torch.ones_like(probs[:, :, 0]), atol=1e-5):
        raise ValueError('Invalid cached probabilities or features')


def evaluate(cache, output, strategy):
    validate_cache(cache)
    names, groups, fractions = cache['names'], cache['groups'], cache['fractions']
    n = len(groups)
    targets = cache['targets']
    repeated_targets, repeated_groups = targets.repeat(len(fractions)), groups*len(fractions)
    plans = [(c, False) for c in subsets(len(names), strategy)]
    plans.append((tuple(range(len(names)-1)), True))
    summary, documents, weights_rows, folds_rows = [], [], [], []
    for indices, image_only in plans:
        start = time.monotonic()
        members = [names[i] for i in indices]
        identifier = '+'.join(members) + ('|image-quality-only' if image_only else '')
        probs = cache['probabilities'][:, list(indices), :]
        quality = cache['quality'][:, :5] if image_only else cache['quality']
        if len(indices) == 1:
            weights = torch.ones(len(repeated_targets), 1)
            fixed = torch.zeros(len(repeated_targets), dtype=torch.long)
            folds = []
        else:
            weights, fixed, folds = base.crossfit(probs, quality, repeated_targets, repeated_groups)
        folds_rows.extend({'subset': identifier, **fold} for fold in folds)
        methods = base.predictions(probs, weights, fixed)
        for fi, fraction in enumerate(fractions):
            sl = slice(fi*n, (fi+1)*n)
            oracle = float(probs[sl].argmax(2).eq(targets[:, None]).any(1).float().mean())
            for method, scores in methods.items():
                pred = scores[sl]
                row = {'subset': identifier, 'expert_count': len(indices), 'removed': '+'.join(x for x in names if x not in members), 'quality_policy': 'image-only' if image_only else 'image-and-availability', 'fraction': fraction, 'method': method, **base.measure(pred, targets), 'oracle_accuracy': oracle}
                summary.append(row)
                if method == 'soft_gate':
                    for group in sorted(set(groups)):
                        mask = torch.tensor([g == group for g in groups])
                        documents.append({'subset': identifier, 'fraction': fraction, 'group': group, **base.measure(pred[mask], targets[mask])})
            for j, name in enumerate(members):
                weights_rows.append({'subset': identifier, 'fraction': fraction, 'expert': name, 'mean_weight': float(weights[sl, j].mean()), 'hard_selection_rate': float(weights[sl].argmax(1).eq(j).float().mean())})
        print(json.dumps({'subset': identifier, 'expert_count': len(indices), 'seconds': time.monotonic()-start}), flush=True)
    full = {(r['fraction'], r['method']): r for r in summary if r['expert_count'] == len(names)}
    for row in summary:
        for metric in ('accuracy', 'balanced_accuracy', 'macro_f1', 'val_loss'):
            row[f'delta_{metric}'] = row[metric] - full[row['fraction'], row['method']][metric]
    base.write_csv(output/'subset-comparison.csv', summary)
    base.write_csv(output/'leave-one-out.csv', [r for r in summary if r['expert_count'] == len(names)-1 and r['quality_policy'] == 'image-and-availability'])
    base.write_csv(output/'subset-by-document.csv', documents)
    base.write_csv(output/'subset-weights.csv', weights_rows)
    (output/'subset-folds.json').write_text(json.dumps(folds_rows, indent=2))
    return len(plans)


def run(config, output, names, context, threads, per_class, batch, fractions, strategy, cache_path=None, prior_report=None):
    if threads < 1:
        raise ValueError('Threads must be positive')
    torch.set_num_threads(threads)
    output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=threads):
        if cache_path is None:
            cache = build_cache(config, names, context, per_class, batch, fractions, prior_report)
            validate_cache(cache)
            cache_path = output/'expert-probabilities.pt'
            torch.save(cache, cache_path)
        else:
            cache = torch.load(cache_path, map_location='cpu', weights_only=True)
        cache_hash = digest(cache_path)
        count = evaluate(cache, output, strategy)
        if digest(cache_path) != cache_hash:
            raise ValueError('Cache changed during evaluation')
    report = {k: cache[k] for k in ('version', 'names', 'classes', 'fractions', 'context_sha256', 'experts', 'seed', 'per_class', 'test_evaluated', 'prior_report')}
    report.update(status='COMPLETE', strategy=strategy, combinations=count-1, extra_image_only_control=1, cache_path=str(cache_path), cache_sha256=cache_hash, samples=len(cache['ids']), threads=threads, protocol='Frozen expert probabilities; leave-one-validation-document-out gate refit for each subset; all damage variants kept together. Metadata availability held constant across subsets, plus original image-only visual control. Class prediction metrics, not retrieval. Uncalibrated probabilities; exploratory validation, not independent test. Cache reuse evaluates cached evidence only, not current checkpoint files.')
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f'Expert ablation report: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Frozen expert subset ablation using cached class probabilities')
    parser.add_argument('--models', nargs='+', default=base.DEFAULT_MODELS)
    parser.add_argument('--context', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--prior-report', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--per-class', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--fractions', nargs='+', type=float, default=base.FRACTIONS)
    parser.add_argument('--strategy', choices=STRATEGIES, default='leave-one-out')
    args = parser.parse_args()
    if not args.cache and not args.context:
        parser.error('--context is required when building a cache')
    if args.cache and (args.context or args.prior_report):
        parser.error('Cache reuse takes its context and sample protocol from the cache')
    run(QueueConfiguration.defaults(), args.output, args.models, args.context, args.threads, args.per_class, args.batch_size, args.fractions, args.strategy, args.cache, args.prior_report)


if __name__ == '__main__':
    main()
