from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn.functional import normalize
from threadpoolctl import threadpool_limits

from pictoglyphml.evaluation.common_retrieval import prepare_vectors, aggregate
from pictoglyphml.training.context_research.analysis import completed_run, read_rows, snapshot, write_csv, SUCCESS
from pictoglyphml.training.extended.data import load_context, value
from pictoglyphml.training.context_research.encoding import dates
from pictoglyphml.training.queue.configuration import QueueConfiguration
from pictoglyphml.training.queue.integrity import digest

THREADS = 2
WEIGHT = .05
YEAR_SCALE = 100.
SEED = 17
QUERY_BATCH = 128
REFERENCE_BATCH = 8192
FIELDS = ('representation', 'period')
MODES = ('visual', 'context', 'shuffled', 'availability')


def document_context(rows, context):
    records = {}
    for row in rows:
        if row['id'] not in context:
            raise ValueError('Missing reviewed context row')
        record = context[row['id']]
        signature = (*[value(record, f) for f in FIELDS], dates(record))
        if records.setdefault(row['group'], signature) != signature:
            raise ValueError('Inconsistent context within document')
    return records


def context_score(a, b, availability=False):
    scores = [0. if not x or not y else 1. if availability or x == y else -1. for x, y in zip(a[:2], b[:2])]
    scores.append(0. if a[2] is None or b[2] is None else 1. if availability else 2 * math.exp(-abs(a[2][0] - b[2][0]) / YEAR_SCALE) - 1)
    return sum(scores) / 3


def group_scores(train, validation, mode, seed):
    ref_groups, query_groups = sorted(train), sorted(validation)
    if set(ref_groups) & set(query_groups):
        raise ValueError('Document crosses partitions')
    mapping = {g: g for g in query_groups}
    if mode == 'shuffled':
        if len(query_groups) < 2:
            raise ValueError('Shuffling needs at least two validation documents')
        order = query_groups.copy()
        random.Random(seed).shuffle(order)
        mapping = dict(zip(order, order[1:] + order[:1]))
    matrix = torch.tensor([[0. if mode == 'visual' else context_score(validation[mapping[q]], train[r], mode == 'availability') for r in ref_groups] for q in query_groups], dtype=torch.float32)
    return matrix, {g: i for i, g in enumerate(ref_groups)}, {g: i for i, g in enumerate(query_groups)}, mapping


@torch.inference_mode()
def exact_rank(ref, qry, ref_labels, qry_labels, ref_groups, qry_groups, context, weight=WEIGHT, query_batch=QUERY_BATCH, reference_batch=REFERENCE_BATCH):
    ref, qry = normalize(ref.float(), dim=1), normalize(qry.float(), dim=1)
    result, nearest = [], []
    for start in range(0, len(qry), query_batch):
        q, labels, qg = qry[start:start+query_batch], qry_labels[start:start+query_batch], qry_groups[start:start+query_batch]
        best = torch.full((len(q),), -torch.inf)
        top = best.clone()
        best_id = torch.full((len(q),), len(ref), dtype=torch.long)
        top_id = best_id.clone()
        def scores_at(r):
            scores = q @ ref[r:r+reference_batch].T
            if weight:
                scores.add_(context[qg[:, None], ref_groups[r:r+reference_batch][None, :]], alpha=weight)
            return scores
        for r in range(0, len(ref), reference_batch):
            scores = scores_at(r)
            score, index = scores.max(1)
            update = score > top
            top, top_id = torch.where(update, score, top), torch.where(update, index+r, top_id)
            match = (labels[:, None] == ref_labels[r:r+reference_batch]) & (labels[:, None] >= 0)
            score, index = scores.masked_fill(~match, -torch.inf).max(1)
            update = score > best
            best, best_id = torch.where(update, score, best), torch.where(update, index+r, best_id)
        count = torch.zeros(len(q), dtype=torch.long)
        for r in range(0, len(ref), reference_batch):
            scores = scores_at(r)
            indices = torch.arange(r, r+scores.shape[1])
            count += ((scores > best[:, None]) | ((scores == best[:, None]) & (indices < best_id[:, None]))).sum(1)
        result.extend(torch.where(best_id < len(ref), count+1, 0).tolist())
        nearest.extend(top_id.tolist())
    return result, nearest


def run(config, model, context_path, output, threads):
    job = next((j for j in snapshot(config) if j['id'] == model), None)
    if not job or job['status'] not in SUCCESS or job['trainer'] not in {'visual', 'specialist'}:
        raise ValueError('Expected a completed visual-only model')
    item = completed_run(config, job)
    rows = read_rows(item['manifest'])
    context_hash = digest(context_path)
    context = load_context(context_path, rows)
    torch.set_num_threads(threads)
    output.mkdir(parents=True, exist_ok=False)
    summaries, group_results, class_results = [], [], []
    with threadpool_limits(limits=threads):
        reference, query, ref, qry, ref_labels, qry_labels = prepare_vectors(item, rows)
        train, validation = document_context(reference, context), document_context(query, context)
        for mode in MODES:
            start = time.monotonic()
            matrix, rg, qg, mapping = group_scores(train, validation, mode, SEED)
            ranks, nearest = exact_rank(ref, qry, ref_labels, qry_labels, torch.tensor([rg[r['group']] for r in reference]), torch.tensor([qg[r['group']] for r in query]), matrix, 0. if mode == 'visual' else WEIGHT)
            detail = [{'id': r['id'], 'label': r['label'], 'group': r['group'], 'rank': rank, 'nearest_id': reference[i]['id'], 'nearest_label': reference[i]['label']} for r, rank, i in zip(query, ranks, nearest)]
            summary = {'model': model, 'mode': mode, 'queries': len(ranks), 'unsupported': ranks.count(0), 'top_1': sum(r == 1 for r in ranks)/len(ranks), 'top_5': sum(0 < r <= 5 for r in ranks)/len(ranks), 'mrr': sum(1/r for r in ranks if r)/len(ranks), 'elapsed_seconds': time.monotonic()-start}
            summaries.append(summary)
            group_results.extend(aggregate(mode, detail, 'group'))
            class_results.extend(aggregate(mode, detail, 'label'))
            write_csv(output / f'{mode}-ranks.csv', detail)
            print(json.dumps(summary), flush=True)
            if mode == 'shuffled':
                (output/'shuffle.json').write_text(json.dumps(mapping, indent=2), encoding='utf-8')
    if digest(item['vector_path']) != item['summary']['vectors_sha256'] or digest(context_path) != context_hash or digest(item['manifest']) != item['summary']['release_sha256']:
        raise ValueError('Evidence changed during evaluation')
    write_csv(output/'comparison.csv', summaries)
    write_csv(output/'per-document.csv', group_results)
    write_csv(output/'per-class.csv', class_results)
    report = {'model': item['summary'], 'context_sha256': context_hash, 'weight': WEIGHT, 'year_scale': YEAR_SCALE, 'seed': SEED, 'train_documents': len(train), 'validation_documents': len(validation), 'test_evaluated': False, 'protocol': 'Full train reference, exact ranks, manifest-order ties. Fixed cosine + 0.05 * average signed representation, period and midpoint date similarities. Missing pairs neutral. Shuffle validation documents only. Availability control rewards co-observed fields regardless of values. No parameter tuning.', 'results': summaries}
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Context reranking report: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='CPU-only frozen visual embedding context reranking')
    parser.add_argument('--model', default='ancient-cnn')
    parser.add_argument('--context', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=THREADS)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    run(QueueConfiguration.defaults(), args.model, args.context, args.output, args.threads)


if __name__ == '__main__':
    main()
