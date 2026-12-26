from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WEIGHT = 0.05
SMOOTHING = 0.1
SEED = 17
THREADS = 6
MISSING = {'', 'unknown', 'uncertain', 'none', 'null', 'n/a', 'not recorded'}
MODES = ('visual', 'representation', 'frequency', 'graph', 'graph-shuffled')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def clean(value):
    value = (value or '').strip()
    return '' if value.casefold() in MISSING else value


@dataclass(frozen=True)
class TrainingGraph:
    groups: tuple[str, ...]
    labels: tuple[str, ...]
    counts: np.ndarray
    representation: dict[str, str]

    @classmethod
    def load(cls, path, manifest, release_sha, context_path):
        development = {r['id']: r for r in manifest if r['partition'] in ('train', 'validation')}
        require(len(development) == sum(r['partition'] in ('train', 'validation') for r in manifest), 'Duplicate development identity')
        train = [r for r in development.values() if r['partition'] == 'train']
        validation = [r for r in development.values() if r['partition'] == 'validation']
        groups = tuple(sorted({r['group'] for r in train}))
        labels = tuple(sorted({r['label'] for r in train}))
        partitions = {g: 'train' for g in groups}
        for r in validation:
            require(partitions.get(r['group']) != 'train', 'Document crosses partitions')
            partitions[r['group']] = 'validation'
        require(groups and labels and validation, 'Missing development partitions')
        expected = Counter((r['group'], r['label']) for r in train)
        expected_representation, seen = {}, set()
        with Path(context_path).open(encoding='utf-8-sig', newline='') as stream:
            for r in csv.DictReader(stream):
                identifier = r['id']
                require(identifier in development and identifier not in seen and r['sha256'] == development[identifier]['sha256'], 'Invalid context record')
                seen.add(identifier)
                group = development[identifier]['group']
                value = clean(r.get('representation'))
                require(clean(r.get('reviewer')) and clean(r.get('evidence')), 'Unreviewed context')
                require(expected_representation.setdefault(group, value) == value, 'Conflicting source representation')
        actual, representation, documents = {}, {}, {}
        context_sha = digest(context_path)
        with sqlite3.connect(f'{Path(path).resolve().as_uri()}?mode=ro', uri=True) as db:
            db.execute('BEGIN')
            for identifier, raw in db.execute("SELECT id,properties FROM node WHERE kind='Manuscript'"):
                p = json.loads(raw)
                if p.get('release_sha256') != release_sha:
                    continue
                group = p['group']
                require(group in partitions and p['partition'] == partitions[group] and group not in documents.values(), 'Invalid manuscript identity')
                documents[identifier] = group
            require(set(documents.values()) == set(partitions), 'Graph document coverage mismatch')
            for source, target_raw, edge_raw in db.execute("SELECT e.source,n.properties,e.properties FROM edge e JOIN node n ON n.id=e.target WHERE e.relation='TRAIN_LABEL_FREQUENCY' AND n.kind='PublisherLabel'"):
                if source not in documents:
                    continue
                p, e = json.loads(target_raw), json.loads(edge_raw)
                group = documents[source]
                require(partitions[group] == 'train' and e.get('partition') == 'train' and p.get('release_sha256') == release_sha, 'Non-training frequency edge')
                key = group, p['label']
                require(key not in actual and type(e.get('count')) is int and e['count'] > 0, 'Invalid frequency edge')
                actual[key] = e['count']
            for source, assertion, evidence in db.execute("SELECT e.source,a.properties,v.properties FROM edge e JOIN node a ON a.id=e.target JOIN edge s ON s.source=a.id AND s.relation='SUPPORTED_BY' JOIN node v ON v.id=s.target WHERE e.relation='HAS_ASSERTION' AND a.kind='MetadataAssertion' AND v.kind='ContextEvidence'"):
                if source not in documents:
                    continue
                p, ev = json.loads(assertion), json.loads(evidence)
                if p.get('field') != 'representation':
                    continue
                group = documents[source]
                require(p.get('status') == 'reviewed_catalogue_assertion' and ev.get('context_sha256') == context_sha, 'Unverified context evidence')
                require(group not in representation, 'Ambiguous representation assertion')
                representation[group] = clean(p['value'])
        require(actual == expected, 'Graph frequencies do not match frozen training manifest')
        require(all(representation.get(g, '') == expected_representation.get(g, '') for g in partitions), 'Graph representation mismatch')
        counts = np.array([[actual.get((g, label), 0) for label in labels] for g in groups], dtype=np.float64)
        return cls(groups, labels, counts, {g: representation.get(g, '') for g in partitions})

    def scores(self, query_groups, mode):
        require(mode in MODES, 'Unknown mode')
        global_prior = self.counts.sum(axis=0) / self.counts.sum()
        mapping = dict(zip(query_groups, query_groups))
        if mode == 'graph-shuffled':
            order = list(query_groups)
            require(len(order) > 1, 'Shuffling needs multiple documents')
            random.Random(SEED).shuffle(order)
            mapping = dict(zip(order, order[1:] + order[:1]))
        if mode in ('visual', 'representation'):
            matrix = [[0. if mode == 'visual' or not self.representation[q] or not self.representation[r] else 1. if self.representation[q] == self.representation[r] else -1. for r in self.groups] for q in query_groups]
        else:
            matrix = []
            for q in query_groups:
                if mode == 'frequency':
                    score = np.tanh(np.log(global_prior * len(self.labels)))
                else:
                    value = self.representation[mapping[q]]
                    mask = np.array([bool(value) and self.representation[g] == value for g in self.groups])
                    if mask.any():
                        matching = self.counts[mask].sum(axis=0)
                        conditional = (matching / matching.sum() + SMOOTHING * global_prior) / (1 + SMOOTHING)
                        score = np.tanh(np.log(conditional / global_prior))
                    else:
                        score = np.zeros_like(global_prior)
                matrix.append(score.tolist())
        return np.array(matrix, dtype=np.float32), mapping


def run(config, model, graph_path, context_path, output, threads):
    import torch
    from threadpoolctl import threadpool_limits
    from pictoglyphml.evaluation.common_retrieval import aggregate, prepare_vectors
    from pictoglyphml.evaluation.context_reranking import exact_rank
    from pictoglyphml.training.context_research.analysis import SUCCESS, completed_run, read_rows, snapshot, write_csv

    job = next((j for j in snapshot(config) if j['id'] == model), None)
    require(job and job['status'] in SUCCESS and job['trainer'] in {'visual', 'specialist'}, 'Completed visual model required')
    item = completed_run(config, job)
    manifest = read_rows(item['manifest'])
    hashes = {str(p): digest(p) for p in (graph_path, context_path, item['manifest'], item['vector_path'])}
    graph = TrainingGraph.load(graph_path, manifest, item['summary']['release_sha256'], context_path)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)
    summaries, documents, classes = [], [], []
    with threadpool_limits(limits=threads):
        reference, query, ref, qry, ref_labels, qry_labels = prepare_vectors(item, manifest)
        require(graph.labels == tuple(sorted({r['label'] for r in reference})), 'Label ordering mismatch')
        query_groups = sorted({r['group'] for r in query})
        qg = {g: i for i, g in enumerate(query_groups)}
        rg = {g: i for i, g in enumerate(graph.groups)}
        query_indices = torch.tensor([qg[r['group']] for r in query])
        document_indices = torch.tensor([rg[r['group']] for r in reference])
        for mode in MODES:
            start = time.monotonic()
            matrix, mapping = graph.scores(query_groups, mode)
            indices = document_indices if mode in ('visual', 'representation') else ref_labels
            ranks, nearest = exact_rank(ref, qry, ref_labels, qry_labels, indices, query_indices, torch.from_numpy(matrix), 0. if mode == 'visual' else WEIGHT)
            detail = [{'id': r['id'], 'label': r['label'], 'group': r['group'], 'rank': rank, 'nearest_id': reference[i]['id'], 'nearest_label': reference[i]['label']} for r, rank, i in zip(query, ranks, nearest)]
            if mode == 'visual':
                baseline = ranks
            summary = {'mode': mode, 'queries': len(ranks), 'top_1': sum(r == 1 for r in ranks)/len(ranks), 'top_5': sum(0 < r <= 5 for r in ranks)/len(ranks), 'mrr': sum(1/r for r in ranks if r)/len(ranks), 'net_top1': sum(r == 1 for r in ranks)-sum(r == 1 for r in baseline), 'elapsed_seconds': time.monotonic()-start}
            summaries.append(summary)
            documents.extend(aggregate(mode, detail, 'group'))
            classes.extend(aggregate(mode, detail, 'label'))
            write_csv(output/f'{mode}-ranks.csv', detail)
            if mode == 'graph-shuffled':
                (output/'shuffle.json').write_text(json.dumps(mapping, indent=2), encoding='utf-8')
            print(json.dumps(summary), flush=True)
    require(all(digest(p) == h for p, h in hashes.items()), 'Input evidence changed during evaluation')
    write_csv(output/'comparison.csv', summaries)
    write_csv(output/'per-document.csv', documents)
    write_csv(output/'per-class.csv', classes)
    (output/'report.json').write_text(json.dumps({'model': item['summary'], 'source_hashes': hashes, 'weight': WEIGHT, 'smoothing': SMOOTHING, 'seed': SEED, 'test_evaluated': False, 'protocol': 'Frozen cosine plus bounded reference-class enrichment from training-only manuscript-label frequency edges. Conditional frequency relative to global prior; neutral when representation missing. Direct signed representation and global frequency controls. Shuffled validation manuscript representation. No validation labels used in scoring. All query labels used only for evaluation. Fixed exploratory parameters.', 'results': summaries}, indent=2), encoding='utf-8')
    print(f'Graph retrieval report: {output}', flush=True)


def main():
    from pictoglyphml.training.queue.configuration import QueueConfiguration
    parser = argparse.ArgumentParser(description='Training-only graph relationship retrieval')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--model', default='ancient-cnn')
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--context', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=THREADS)
    args = parser.parse_args()
    require(args.threads > 0, 'Positive threads required')
    run(QueueConfiguration(root=args.root.resolve(), repository=Path.cwd()), args.model, args.graph, args.context, args.output, args.threads)


if __name__ == '__main__':
    main()
