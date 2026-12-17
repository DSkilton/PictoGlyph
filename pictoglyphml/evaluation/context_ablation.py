from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

FEATURES = ('representation', 'period', 'chronology')
CONDITIONS = {'visual': (), 'representation': ('representation',), 'period': ('period',), 'chronology': ('chronology',), 'without-representation': ('period', 'chronology'), 'without-period': ('representation', 'chronology'), 'without-chronology': ('representation', 'period'), 'all': FEATURES}
WEIGHT = .05
YEAR_SCALE = 100.
THREADS = 4


def feature_scores(a, b):
    categorical = tuple(0. if not x or not y else 1. if x == y else -1. for x, y in zip(a[:2], b[:2]))
    chronological = 0. if a[2] is None or b[2] is None else 2 * math.exp(-abs(a[2][0] - b[2][0]) / YEAR_SCALE) - 1
    return dict(zip(FEATURES, (*categorical, chronological)))


def score_matrix(train, validation, fields):
    if set(train) & set(validation):
        raise ValueError('Document crosses partitions')
    if not set(fields) <= set(FEATURES) or len(fields) != len(set(fields)):
        raise ValueError('Unknown or repeated feature')
    refs, queries = sorted(train), sorted(validation)
    matrix = torch.tensor([[sum(feature_scores(validation[q], train[r])[f] for f in fields) / len(FEATURES) for r in refs] for q in queries], dtype=torch.float32)
    return matrix, {g:i for i,g in enumerate(refs)}, {g:i for i,g in enumerate(queries)}


def paired_metrics(baseline, current):
    if len(baseline) != len(current) or not baseline:
        raise ValueError('Expected nonempty paired ranks')
    if any(a < 0 or b < 0 or (a == 0) != (b == 0) for a,b in zip(baseline,current)):
        raise ValueError('Invalid ranks or changed reference support')
    n = len(current)
    corrected = sum(a != 1 and b == 1 for a,b in zip(baseline,current))
    regressed = sum(a == 1 and b != 1 for a,b in zip(baseline,current))
    return {'queries':n, 'unsupported':current.count(0), 'top_1':sum(b == 1 for b in current)/n, 'top_5':sum(0 < b <= 5 for b in current)/n, 'mrr':sum(1/b for b in current if b)/n, 'improved':sum(0 < b < a for a,b in zip(baseline,current)), 'worsened':sum(0 < a < b for a,b in zip(baseline,current)), 'corrected':corrected, 'regressed':regressed, 'unchanged':sum(a == b for a,b in zip(baseline,current)), 'net_top1':corrected-regressed, 'delta_top1_pp':100*(corrected-regressed)/n}


def run(config, model, context_path, output, threads):
    from pictoglyphml.evaluation.context_reranking import document_context, exact_rank
    from pictoglyphml.evaluation.common_retrieval import prepare_vectors
    from pictoglyphml.training.context_research.analysis import completed_run, read_rows, snapshot, write_csv, SUCCESS
    from pictoglyphml.training.extended.data import load_context
    from pictoglyphml.training.queue.integrity import digest

    job = next((j for j in snapshot(config) if j['id'] == model), None)
    if not job or job['status'] not in SUCCESS or job['trainer'] not in {'visual', 'specialist'}:
        raise ValueError('Expected a completed visual-only model')
    item = completed_run(config, job)
    context_hash = digest(context_path)
    rows = read_rows(item['manifest'])
    context = load_context(context_path, rows)
    torch.set_num_threads(threads)
    output.mkdir(parents=True, exist_ok=False)
    summaries, by_document, by_class = [], [], []
    with threadpool_limits(limits=threads):
        reference, query, ref, qry, ref_labels, qry_labels = prepare_vectors(item, rows)
        train, validation = document_context(reference, context), document_context(query, context)
        groups = {field:defaultdict(list) for field in ('group', 'label')}
        for i,row in enumerate(query):
            for field,lookup in groups.items():
                lookup[row[field]].append(i)
        baseline = None
        for mode,fields in CONDITIONS.items():
            start = time.monotonic()
            matrix, rg, qg = score_matrix(train, validation, fields)
            ranks, nearest = exact_rank(ref, qry, ref_labels, qry_labels, torch.tensor([rg[r['group']] for r in reference]), torch.tensor([qg[r['group']] for r in query]), matrix, WEIGHT if fields else 0.)
            if baseline is None:
                baseline = ranks
            summary = {'mode':mode, **paired_metrics(baseline,ranks), 'elapsed_seconds':time.monotonic()-start}
            summaries.append(summary)
            for field,lookup in groups.items():
                target = by_document if field == 'group' else by_class
                for key,indices in sorted(lookup.items()):
                    target.append({'mode':mode, field:key, **paired_metrics([baseline[i] for i in indices],[ranks[i] for i in indices])})
            write_csv(output/f'{mode}-ranks.csv', [{'id':r['id'],'label':r['label'],'group':r['group'],'rank':rank,'nearest_id':reference[i]['id'],'nearest_label':reference[i]['label']} for r,rank,i in zip(query,ranks,nearest)])
            print(json.dumps(summary), flush=True)
    if digest(item['vector_path']) != item['summary']['vectors_sha256'] or digest(context_path) != context_hash or digest(item['manifest']) != item['summary']['release_sha256']:
        raise ValueError('Evidence changed during evaluation')
    write_csv(output/'comparison.csv', summaries)
    write_csv(output/'per-document.csv', by_document)
    write_csv(output/'per-class.csv', by_class)
    (output/'report.json').write_text(json.dumps({'model':item['summary'],'context_sha256':context_hash,'weight':WEIGHT,'year_scale':YEAR_SCALE,'conditions':CONDITIONS,'train_documents':len(train),'validation_documents':len(validation),'test_evaluated':False,'protocol':'Exploratory feature ablation after observing validation results. Fixed denominator of three preserves original per-feature weighting; no weight tuning. Full train reference, manifest-order ties, missing pairs neutral. Date is catalogue edition midpoint, not composition.','results':summaries},indent=2,allow_nan=False),encoding='utf-8')
    print(f'Context ablation report: {output}', flush=True)


def main():
    from pictoglyphml.training.queue.configuration import QueueConfiguration
    parser = argparse.ArgumentParser(description='CPU-only fixed-weight context feature ablation')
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
