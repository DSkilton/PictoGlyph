from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from pictoglyphml.training.context_research.analysis import SUCCESS, TRAINERS, completed_run, read_rows, snapshot, write_csv
from pictoglyphml.training.extended.metrics import ranks
from pictoglyphml.training.queue.configuration import QueueConfiguration
from pictoglyphml.training.queue.integrity import digest

CPU_THREADS = 2
QUERY_BATCH = 128
REFERENCE_BATCH = 8192


def prepare_vectors(run, rows):
    reference = [r for r in rows if r['partition'] == 'train']
    query = [r for r in rows if r['partition'] == 'validation']
    development = reference + query
    expected = {r['id'] for r in development}
    if len(expected) != len(development) or not reference or not query:
        raise ValueError('Invalid development manifest')
    with np.load(run['vector_path'], allow_pickle=False) as archive:
        ids = archive['ids'].astype(str).tolist()
        vectors = archive[run['vector_key']]
        if len(ids) != len(set(ids)) or set(ids) != expected or vectors.ndim != 2 or len(vectors) != len(ids):
            raise ValueError('Saved vectors must cover exactly the development IDs')
        if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors.astype(np.float64), axis=1) == 0):
            raise ValueError('Invalid embedding values or zero norm')
        indices = {identifier: i for i, identifier in enumerate(ids)}
        ref = torch.from_numpy(np.ascontiguousarray(vectors[[indices[r['id']] for r in reference]], dtype=np.float32))
        qry = torch.from_numpy(np.ascontiguousarray(vectors[[indices[r['id']] for r in query]], dtype=np.float32))
    labels = {label: i for i, label in enumerate(sorted({r['label'] for r in reference}))}
    return reference, query, ref, qry, torch.tensor([labels[r['label']] for r in reference]), torch.tensor([labels.get(r['label'], -1) for r in query])


def evaluate(run, rows):
    start = time.monotonic()
    reference, query, ref, qry, ref_labels, qry_labels = prepare_vectors(run, rows)
    metrics, result, nearest = ranks(ref, qry, ref_labels, qry_labels, device='cpu', query_batch=QUERY_BATCH, reference_batch=REFERENCE_BATCH)
    if digest(run['vector_path']) != run['summary']['vectors_sha256']:
        raise ValueError('Saved vector archive changed during evaluation')
    detail = [{'id': r['id'], 'label': r['label'], 'group': r['group'], 'rank': rank, 'nearest_id': reference[index]['id'], 'nearest_label': reference[index]['label']} for r, rank, index in zip(query, result, nearest)]
    summary = {**run['summary'], **metrics, 'retrieval_protocol': 'CPU float32 cosine; full train reference; stable manifest-order ties', 'reference_count': len(reference), 'elapsed_seconds': time.monotonic()-start, 'device': 'cpu', 'test_evaluated': False}
    return summary, detail


def aggregate(name, detail, field):
    groups = defaultdict(list)
    for row in detail:
        groups[row[field]].append(row['rank'])
    return [{'job_id': name, field: key, 'queries': len(values), 'top_1': sum(v == 1 for v in values)/len(values), 'top_5': sum(0 < v <= 5 for v in values)/len(values), 'mrr': sum(1/v for v in values if v)/len(values)} for key, values in sorted(groups.items())]


def run(config, output, names):
    jobs = {j['id']: j for j in snapshot(config)}
    selected = []
    if len(names) != len(set(names)):
        raise ValueError('Duplicate model names')
    for name in names:
        job = jobs.get(name)
        if not job or job['status'] not in SUCCESS or job['trainer'] not in TRAINERS:
            raise ValueError(f'Experiment not successfully completed: {name}')
        selected.append(completed_run(config, job))
    if len({r['summary']['release_sha256'] for r in selected}) != 1:
        raise ValueError('Compare models from one frozen release per invocation')
    rows = read_rows(selected[0]['manifest'])
    output.mkdir(parents=True, exist_ok=False)
    summaries, classes, groups = [], [], []
    torch.set_num_threads(CPU_THREADS)
    with threadpool_limits(limits=CPU_THREADS):
        for item in selected:
            name = item['summary']['job_id']
            print(f'Evaluating {name} on CPU; full train reference and validation queries', flush=True)
            summary, detail = evaluate(item, rows)
            summaries.append(summary)
            classes.extend(aggregate(name, detail, 'label'))
            groups.extend(aggregate(name, detail, 'group'))
            write_csv(output/f'{name}-ranks.csv', detail)
            print(json.dumps({k: summary[k] for k in ('job_id', 'top_1', 'top_5', 'mrr', 'elapsed_seconds')}, allow_nan=False), flush=True)
    write_csv(output/'common-retrieval.csv', summaries)
    write_csv(output/'per-class-retrieval.csv', classes)
    write_csv(output/'per-document-retrieval.csv', groups)
    (output/'report.json').write_text(json.dumps({'models': summaries, 'test_evaluated': False, 'note': 'Identical CPU cosine ranking and manifest-order ties; checkpoint selection remains unchanged. Specialist vector checksums were first captured during report generation, not independently pinned at training.'}, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Common retrieval report: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Compare frozen development embeddings using one CPU retrieval protocol')
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(QueueConfiguration.defaults(), args.output, args.models)


if __name__ == '__main__':
    main()
