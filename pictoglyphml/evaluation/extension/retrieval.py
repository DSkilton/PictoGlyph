from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from pictoglyphml.evaluation.hierarchical_pooling import PrototypeBank, class_ranks, unit, BLEND_WEIGHT
from pictoglyphml.evaluation.extension.core import SEED, digest, manifest, metrics, output_directory, write_csv, write_json

SHORTLISTS = (1, 3, 5, 10, 20)
BATCH = 128
GRAPH_RANK = 8
GRAPH_WEIGHT = .05


def staged_scores(bank, queries, k, reference_by_class=None):
    queries = unit(queries.float())
    if not 1 <= k <= bank.classes:
        raise ValueError('Invalid shortlist')
    prototype = bank.max_scores(queries, bank.documents, bank.document_labels)
    shortlist = torch.argsort(prototype, dim=1, descending=True, stable=True)[:, :k]
    result = prototype.clone()
    pairs = 0
    for label in shortlist.unique().tolist():
        mask = (shortlist == label).any(1)
        refs = reference_by_class[label] if reference_by_class is not None else bank.vectors[bank.labels == label]
        pairs += int(mask.sum()) * len(refs)
        best = torch.full((int(mask.sum()),), -torch.inf)
        for start in range(0, len(refs), 8192):
            best = torch.maximum(best, (queries[mask] @ refs[start:start+8192].T).max(1).values)
        result[mask, label] = (1-BLEND_WEIGHT)*best + BLEND_WEIGHT*(queries[mask] @ bank.hierarchy[label])
    # Candidate scores and noncandidate scores are kept on separate rank tiers.
    selected = torch.zeros_like(result, dtype=torch.bool).scatter_(1, shortlist, True)
    return result.masked_fill(~selected, 0) + selected.float()*3 + prototype.masked_fill(selected, 0), pairs, shortlist


class LatentGraph:
    """Low-rank spectral embedding of training manuscript/label/representation edges."""
    def __init__(self, groups, counts, representations, rank=GRAPH_RANK):
        self.reps = sorted({representations.get(g, '') for g in groups} - {''})
        if not self.reps:
            raise ValueError('No training representation relationships')
        counts = np.asarray(counts, dtype=np.float64)
        if counts.ndim != 2 or len(counts) != len(groups) or (counts < 0).any() or (counts.sum(0) == 0).any() or (counts.sum(1) == 0).any():
            raise ValueError('Invalid graph counts')
        # Each manuscript contributes equal total edge mass, then balance label degree.
        weights = counts / counts.sum(1, keepdims=True)
        weights /= np.sqrt(weights.sum(0, keepdims=True))
        rep = np.array([[float(representations.get(g, '') == r) for r in self.reps] for g in groups])
        rep /= np.sqrt(np.maximum(rep.sum(0, keepdims=True), 1))
        adjacency = np.concatenate((weights, rep), axis=1)
        _, s, vt = np.linalg.svd(adjacency, full_matrices=False)
        k = min(rank, len(s))
        latent = vt[:k].T * np.sqrt(s[:k])
        self.labels = unit(torch.tensor(latent[:counts.shape[1]], dtype=torch.float32))
        self.context = unit(torch.tensor(latent[counts.shape[1]:], dtype=torch.float32))
        self.rank = k

    def score(self, representations):
        result = torch.zeros((len(representations), len(self.labels)))
        for rep in set(representations):
            if rep in self.reps:
                result[torch.tensor([r == rep for r in representations])] = self.context[self.reps.index(rep)] @ self.labels.T
        return result


def evaluation(bank, qry, targets, rows, reps, modes, latent=None):
    ranks = {mode: [] for mode in modes}
    timing = {mode: 0. for mode in modes}
    pairs, hit = {}, {}
    mapping = {}
    reference_by_class = {label: bank.vectors[bank.labels == label] for label in range(bank.classes)} if any(m.startswith('staged-') for m in modes) else None
    if latent is not None:
        groups = sorted({r['group'] for r in rows})
        shuffled = groups.copy()
        random.Random(SEED).shuffle(shuffled)
        mapping = dict(zip(shuffled, shuffled[1:]+shuffled[:1]))
        rep_by_group = {r['group']: value for r, value in zip(rows, reps)}
        shuffled_reps = [rep_by_group[mapping[r['group']]] for r in rows]
    for start in range(0, len(qry), BATCH):
        end = start+BATCH
        q, t = unit(qry[start:end].float()), targets[start:end]
        for mode in modes:
            tick = time.perf_counter()
            if mode == 'image-max':
                score = bank.max_scores(q, bank.vectors, bank.labels)
            elif mode == 'document-max':
                score = bank.max_scores(q, bank.documents, bank.document_labels)
            elif mode == 'image-plus-hierarchy':
                score = (1-BLEND_WEIGHT)*bank.max_scores(q, bank.vectors, bank.labels) + BLEND_WEIGHT*(q @ bank.hierarchy.T)
            elif mode.startswith('staged-'):
                score, count, shortlist = staged_scores(bank, q, int(mode.split('-')[-1]), reference_by_class)
                pairs[mode] = pairs.get(mode, 0) + count + len(q)*len(bank.documents)
                hit[mode] = hit.get(mode, 0) + int((shortlist == t[:, None]).any(1).sum())
            elif mode in ('latent', 'latent-shuffled'):
                score = bank.max_scores(q, bank.vectors, bank.labels) + GRAPH_WEIGHT*latent.score((reps if mode == 'latent' else shuffled_reps)[start:end])
            else:
                raise ValueError(mode)
            rank, _ = class_ranks(score, t)
            ranks[mode].extend(rank.tolist())
            timing[mode] += time.perf_counter()-tick
    return ranks, timing, pairs, hit, mapping


def run(args):
    from pictoglyphml.evaluation.common_retrieval import prepare_vectors
    from pictoglyphml.training.context_research.analysis import SUCCESS, TRAINERS, completed_run, snapshot
    from pictoglyphml.knowledge_graph.retrieval import TrainingGraph
    from pictoglyphml.training.queue.configuration import QueueConfiguration
    path, rows = manifest(args.root)
    config = QueueConfiguration(root=args.root, repository=Path.cwd())
    jobs = {j['id']:j for j in snapshot(config)}
    graph = TrainingGraph.load(args.graph, rows, digest(path), args.context)
    sources = {str(p):digest(p) for p in (path,args.graph,args.context)}
    output_directory(args.output)
    summaries, details = [], []
    torch.set_num_threads(args.threads)
    with torch.inference_mode(), threadpool_limits(limits=args.threads):
        for name in args.models:
            job = jobs[name]
            if job['status'] not in SUCCESS or job['trainer'] not in TRAINERS:
                raise ValueError(f'Incomplete model: {name}')
            item = completed_run(config, job)
            if item['summary']['release_sha256'] != digest(path):
                raise ValueError('Release mismatch')
            sources[str(item['vector_path'])] = digest(item['vector_path'])
            reference, query, ref, qry, labels, targets = prepare_vectors(item, rows)
            bank = PrototypeBank(ref, labels, [r['group'] for r in reference], graph.representation)
            reps = [graph.representation.get(r['group'],'') for r in query]
            latent = LatentGraph(graph.groups, graph.counts, graph.representation) if args.action == 'latent' else None
            modes = ['image-max', 'latent', 'latent-shuffled'] if latent else ['image-max', 'document-max', 'image-plus-hierarchy']+[f'staged-{k}' for k in SHORTLISTS if k <= bank.classes]
            if args.action == 'damage':
                from pictoglyphml.evaluation.robustness_benchmark import CheckpointAdapter, damage, select_rows, DEFAULT_FRACTIONS
                adapter = CheckpointAdapter(config, job, item, rows)
                query = select_rows(rows, args.per_class, SEED)
                targets = torch.tensor([adapter.classes.get(r['label'], -1) for r in query])
                reps = [graph.representation.get(r['group'],'') for r in query]
                images = adapter.load_images(query)
                fractions = DEFAULT_FRACTIONS
                modes = ['image-max','document-max','image-plus-hierarchy']
            else:
                fractions = (0.,)
            for fraction in fractions:
                if args.action == 'damage':
                    vectors = []
                    for start in range(0,len(images),32):
                        part = images[start:start+32]
                        vectors.append(adapter.forward(damage(part,[r['id'] for r in query[start:start+32]],fraction,SEED))[1])
                    qry = torch.cat(vectors)
                result, timing, pairs, hit, shuffle = evaluation(bank,qry,targets,query,reps,modes,latent)
                for mode, ranks in result.items():
                    summary = {'job_id':name,'fraction':fraction,'mode':mode,**metrics(ranks,query),'score_seconds':timing[mode],'dot_products':pairs.get(mode, len(query)*len(reference) if mode=='image-max' else len(query)*len(bank.documents) if mode=='document-max' else None),'shortlist_recall':hit[mode]/len(query) if mode in hit else None}
                    summaries.append(summary)
                    details.extend({'job_id':name,'fraction':fraction,'mode':mode,'id':r['id'],'label':r['label'],'group':r['group'],'rank':rank} for r,rank in zip(query,ranks))
                    print(summary,flush=True)
                if shuffle:
                    write_json(args.output/f'{name}-shuffle.json',shuffle)
    if any(digest(p)!=h for p,h in sources.items()):
        raise ValueError('Input changed during run')
    write_csv(args.output/'comparison.csv',summaries)
    write_csv(args.output/'ranks.csv',details)
    write_json(args.output/'report.json',{'action':args.action,'source_hashes':sources,'test_evaluated':False,'graph_rank':GRAPH_RANK,'graph_weight':GRAPH_WEIGHT,'blend_weight':BLEND_WEIGHT,'protocol':'Distinct character ranks; staged ranks prioritise shortlist before remaining prototype-ranked classes; graph SVD fits training adjacency only, unseen representation neutral. Score times exclude loading and prototype construction; interleaved timings exploratory.'})
    print(f'Retrieval extension: {args.output}',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('staged','damage','latent'))
    for name in ('root','graph','context','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--models',nargs='+',required=True)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--per-class',type=int,default=50)
    a=p.parse_args()
    if a.threads<1 or a.per_class<1 or len(set(a.models))!=len(a.models):
        p.error('Positive threads, sample cap and distinct models required')
    run(a)


if __name__=='__main__':
    main()
