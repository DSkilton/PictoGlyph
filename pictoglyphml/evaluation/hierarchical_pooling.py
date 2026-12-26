from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn.functional import normalize

THREADS = 6
QUERY_BATCH = 128
REFERENCE_BATCH = 8192
BLEND_WEIGHT = 0.25
MODES = ('image-max', 'flat-class-mean', 'document-balanced-mean', 'representation-balanced-mean', 'representation-matched-mean', 'document-max', 'image-plus-hierarchy')


def unit(vectors):
    if not torch.isfinite(vectors).all() or (vectors.norm(dim=-1) <= 1e-12).any():
        raise ValueError('Invalid or degenerate prototype')
    return normalize(vectors, dim=-1)


class PrototypeBank:
    def __init__(self, vectors, labels, groups, representation):
        self.classes = int(labels.max()) + 1
        if set(labels.tolist()) != set(range(self.classes)) or len(groups) != len(labels):
            raise ValueError('Invalid training identities')
        self.vectors = unit(vectors.float())
        self.labels = labels.long()
        self.groups = tuple(groups)
        self.representation = dict(representation)
        self.flat = self._means(self.vectors, self.labels, self.classes)
        keys = sorted(set(zip(groups, labels.tolist())))
        indices = {key: i for i, key in enumerate(keys)}
        memberships = torch.tensor([indices[key] for key in zip(groups, labels.tolist())])
        self.documents = self._means(self.vectors, memberships, len(keys))
        self.document_labels = torch.tensor([label for _, label in keys])
        self.document = self._means(self.documents, self.document_labels, self.classes)
        rep_keys = sorted({(representation.get(group, ''), label) for group, label in keys})
        rep_indices = {key: i for i, key in enumerate(rep_keys)}
        rep_memberships = torch.tensor([rep_indices[(representation.get(group, ''), label)] for group, label in keys])
        self.rep_vectors = self._means(self.documents, rep_memberships, len(rep_keys))
        self.rep_labels = torch.tensor([label for _, label in rep_keys])
        self.hierarchy = self._means(self.rep_vectors, self.rep_labels, self.classes)
        self.matched = {}
        for rep in sorted({r for r, _ in rep_keys} - {''}):
            bank = self.document.clone()
            for i, (value, label) in enumerate(rep_keys):
                if value == rep:
                    bank[label] = self.rep_vectors[i]
            self.matched[rep] = bank

    @staticmethod
    def _means(vectors, memberships, count):
        sums = torch.zeros((count, vectors.shape[1]), dtype=vectors.dtype)
        sums.index_add_(0, memberships, vectors)
        return unit(sums)

    def max_scores(self, query, vectors, labels, reference_batch=REFERENCE_BATCH):
        result = torch.full((len(query), self.classes), -torch.inf)
        for start in range(0, len(vectors), reference_batch):
            scores = query @ vectors[start:start+reference_batch].T
            index = labels[start:start+reference_batch].expand(len(query), -1)
            result.scatter_reduce_(1, index, scores, reduce='amax', include_self=True)
        return result

    def scores(self, query, representations):
        query = unit(query.float())
        image = self.max_scores(query, self.vectors, self.labels)
        document = query @ self.document.T
        hierarchy = query @ self.hierarchy.T
        matched = document.clone()
        for value in set(representations):
            if value in self.matched:
                mask = torch.tensor([r == value for r in representations])
                matched[mask] = query[mask] @ self.matched[value].T
        return {'image-max': image, 'flat-class-mean': query @ self.flat.T, 'document-balanced-mean': document, 'representation-balanced-mean': hierarchy, 'representation-matched-mean': matched, 'document-max': self.max_scores(query, self.documents, self.document_labels), 'image-plus-hierarchy': (1-BLEND_WEIGHT)*image + BLEND_WEIGHT*hierarchy}


def class_ranks(scores, targets):
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite scores')
    supported = targets >= 0
    if (targets >= scores.shape[1]).any():
        raise ValueError('Invalid class target')
    best = scores.gather(1, targets.clamp_min(0)[:, None])
    indices = torch.arange(scores.shape[1])[None, :]
    rank = ((scores > best) | ((scores == best) & (indices < targets[:, None]))).sum(1) + 1
    return torch.where(supported, rank, 0), scores.argmax(1)


def evaluate(bank, query, targets, representations, query_batch=QUERY_BATCH):
    results = {mode: ([], []) for mode in MODES}
    with torch.inference_mode():
        for start in range(0, len(query), query_batch):
            end = start + query_batch
            for mode, scores in bank.scores(query[start:end], representations[start:end]).items():
                ranks, predictions = class_ranks(scores, targets[start:end])
                results[mode][0].extend(ranks.tolist())
                results[mode][1].extend(predictions.tolist())
    return results


def run(config, names, graph_path, context_path, output, threads):
    from threadpoolctl import threadpool_limits
    from pictoglyphml.evaluation.common_retrieval import aggregate, prepare_vectors
    from pictoglyphml.training.context_research.analysis import SUCCESS, TRAINERS, completed_run, read_rows, snapshot, write_csv
    from pictoglyphml.knowledge_graph.retrieval import TrainingGraph, digest

    if len(set(names)) != len(names) or threads < 1:
        raise ValueError('Unique models and positive thread count required')
    jobs = {j['id']: j for j in snapshot(config)}
    items = []
    for name in names:
        job = jobs.get(name)
        if not job or job['status'] not in SUCCESS or job['trainer'] not in TRAINERS:
            raise ValueError(f'Completed model required: {name}')
        items.append(completed_run(config, job))
    if len({i['summary']['release_sha256'] for i in items}) != 1:
        raise ValueError('One frozen release required')
    manifest = read_rows(items[0]['manifest'])
    graph = TrainingGraph.load(graph_path, manifest, items[0]['summary']['release_sha256'], context_path)
    hashes = {str(p): digest(p) for p in (graph_path, context_path, items[0]['manifest'], *(i['vector_path'] for i in items))}
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)
    summaries, documents, classes, models = [], [], [], []
    with threadpool_limits(limits=threads):
        for item in items:
            start = time.monotonic()
            name = item['summary']['job_id']
            reference, query, ref, qry, labels, targets = prepare_vectors(item, manifest)
            if set(r['group'] for r in reference) & set(r['group'] for r in query):
                raise ValueError('Document leakage')
            bank = PrototypeBank(ref, labels, [r['group'] for r in reference], graph.representation)
            print(f'{name}: {len(reference)} images, {len(bank.documents)} manuscript-character prototypes, {len(bank.rep_vectors)} representation-character prototypes, {bank.classes} classes', flush=True)
            results = evaluate(bank, qry, targets, [graph.representation.get(r['group'], '') for r in query])
            class_names = sorted({r['label'] for r in reference})
            for mode, (ranks, predictions) in results.items():
                detail = [{'id': r['id'], 'label': r['label'], 'group': r['group'], 'rank': rank, 'predicted_label': class_names[p]} for r, rank, p in zip(query, ranks, predictions)]
                cls = aggregate(name, detail, 'label')
                doc = aggregate(name, detail, 'group')
                classes.extend({**row, 'mode': mode} for row in cls)
                documents.extend({**row, 'mode': mode} for row in doc)
                summary = {'job_id': name, 'mode': mode, 'queries': len(ranks), 'unsupported': sum(r == 0 for r in ranks), 'top_1': sum(r == 1 for r in ranks)/len(ranks), 'top_5': sum(0 < r <= 5 for r in ranks)/len(ranks), 'mrr': sum(1/r for r in ranks if r)/len(ranks), 'balanced_top_1': sum(row['top_1'] for row in cls)/len(cls), 'macro_document_top_1': sum(row['top_1'] for row in doc)/len(doc)}
                summaries.append(summary)
                write_csv(output/f'{name}-{mode}-ranks.csv', detail)
                print(json.dumps(summary), flush=True)
            models.append({'model': item['summary'], 'reference_images': len(reference), 'document_prototypes': len(bank.documents), 'representation_prototypes': len(bank.rep_vectors), 'character_prototypes': bank.classes, 'elapsed_seconds': time.monotonic()-start})
    if any(digest(path) != expected for path, expected in hashes.items()):
        raise ValueError('Input evidence changed')
    write_csv(output/'comparison.csv', summaries)
    write_csv(output/'per-document.csv', documents)
    write_csv(output/'per-class.csv', classes)
    (output/'report.json').write_text(json.dumps({'models': models, 'results': summaries, 'source_hashes': hashes, 'blend_weight': BLEND_WEIGHT, 'test_evaluated': False, 'protocol': 'Training-only L2-normalised observation vectors; normalised sums within each prototype; equal-weight manuscript pooling, then equal-weight representation pooling (unknown is a separate stratum). Representation-matched prototypes fall back to document-balanced class means if unavailable. Class-level ranking by cosine, alphabetical label tie order; image-max is maximum cosine per class. Unsupported labels score zero. No validation labels used for prototypes or scores. Fixed exploratory blend. Balanced top-1 averages all observed validation classes, including unsupported classes.'}, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Hierarchical pooling report: {output}', flush=True)


def main():
    from pictoglyphml.training.queue.configuration import QueueConfiguration
    parser = argparse.ArgumentParser(description='Frozen embedding hierarchical prototype comparison')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--context', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=THREADS)
    args = parser.parse_args()
    run(QueueConfiguration(root=args.root.resolve(), repository=Path.cwd()), args.models, args.graph, args.context, args.output, args.threads)


if __name__ == '__main__':
    main()
