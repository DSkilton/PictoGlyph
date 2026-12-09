"""Document-disjoint episodic learning: mean versus attention symbol prototypes."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import pg_research_common as c
from .pg_observation_learning import ModalityFusionEncoder


class SetEncoder(nn.Module):
    def __init__(self, dim, attention):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Dropout(0.15), nn.Linear(256, 128))
        self.attention = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 1)) if attention else None

    def forward(self, x):
        z = F.normalize(self.encoder(x), dim=1)
        return z, z, None

    def pool(self, z, labels, classes):
        if self.attention is None:
            sums = torch.zeros((classes, z.shape[1]), device=z.device)
            sums.index_add_(0, labels, z)
        else:
            scores = self.attention(z).squeeze(1)
            maxima = torch.full((classes,), -torch.inf, device=z.device)
            maxima.scatter_reduce_(0, labels, scores.detach(), reduce='amax', include_self=True)
            weights = (scores - maxima[labels]).exp()
            sums = torch.zeros((classes, z.shape[1]), device=z.device)
            sums.index_add_(0, labels, z * weights[:, None])
        return F.normalize(sums, dim=1)


def make_groups(data):
    groups = defaultdict(lambda: defaultdict(list))
    for i,row in enumerate(data.rows[:data.n]):
        groups[int(data.y[i].item())][row['document_component']].append(i)
    return {k: dict(v) for k,v in groups.items() if len(v) >= 2}


def episode(groups, rng, ways, shots, queries):
    all_docs=sorted({doc for g in groups.values() for doc in g})
    for _ in range(100):
        shuffled=rng.permutation(all_docs); cut=max(1,len(shuffled)//2)
        support_docs=set(shuffled[:cut]); query_docs=set(shuffled[cut:])
        eligible=[label for label,g in groups.items() if support_docs.intersection(g) and query_docs.intersection(g)]
        if len(eligible)>=2: break
    else: raise ValueError('Cannot form a globally document-disjoint episode')
    chosen=rng.choice(sorted(eligible),size=min(ways,len(eligible)),replace=False)
    support, query, sy, qy = [], [], [], []
    for target,label in enumerate(chosen):
        g=groups[int(label)]
        a_docs=rng.permutation(sorted(support_docs.intersection(g)))[:shots]
        b_docs=rng.permutation(sorted(query_docs.intersection(g)))[:queries]
        a=[int(rng.choice(g[d])) for d in a_docs]; b=[int(rng.choice(g[d])) for d in b_docs]
        support.extend(a); query.extend(b); sy.extend([target]*len(a)); qy.extend([target]*len(b))
    return support,query,sy,qy,len(chosen)


def train(data,args,groups,seed,arm):
    c.seed_all(seed)
    rng = np.random.default_rng(seed)
    attention = arm == 'attention_joint'
    metadata = arm != 'mean_image'
    model = SetEncoder(data.x.shape[1]+data.m.shape[1], attention).to(data.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=args.lr_patience, threshold=args.min_delta, threshold_mode='abs', min_lr=1e-6)
    stop = c.Stopper(args.patience,args.min_delta)
    rec = c.Recorder(args.output/f'seed-{seed}'/arm,args)
    try:
        for epoch in range(1,args.epochs+1):
            model.train(); losses=[]
            for _ in range(args.episodes):
                s,q,sy,qy,k = episode(groups,rng,args.ways,args.shots,args.queries)
                si,qi = data.subset(s),data.subset(q)
                zs = model(c.features(data,si,args.metadata_dropout,metadata))[0]
                zq = model(c.features(data,qi,args.metadata_dropout,metadata))[0]
                proto = model.pool(zs,data.subset(sy),k)
                loss = F.cross_entropy(20*zq@proto.T,data.subset(qy))
                if not torch.isfinite(loss): raise ValueError('Non-finite episodic loss')
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(loss.item())
            val,proto = c.prototype_eval(model,data,model.pool,metadata)
            improved,finished = stop.update(val['mrr'],epoch)
            if not args.fixed_budget: scheduler.step(val['mrr'])
            rec.record(epoch,{'loss':float(np.mean(losses)), 'validation':val,'best_epoch':stop.epoch,'lr':opt.param_groups[0]['lr']})
            rec.checkpoint('latest.pt',model,opt,epoch=epoch,validation=val,prototypes=proto.cpu(),scheduler=scheduler.state_dict())
            if improved: rec.checkpoint('best.pt',model,opt,epoch=epoch,validation=val,prototypes=proto.cpu(),scheduler=scheduler.state_dict())
            print(f'{seed} {arm} epoch={epoch} loss={np.mean(losses):.4f} MRR={val["mrr"]:.4f}',flush=True)
            if finished and not args.fixed_budget: break
        best = torch.load(rec.directory/'best.pt',map_location=data.device,weights_only=True)
        model.load_state_dict(best['model'])
        result,proto = c.prototype_eval(model,data,model.pool,metadata)
        c.save(rec.directory/'symbol_prototypes.pt',{'classes':data.classes,'vectors':proto.cpu(),'metadata_vocabulary':data.info['metadata_vocabulary']})
        c.write_json(rec.directory/'result.json',{'best':result,'best_epoch':stop.epoch,'last':val,'epochs_ran':epoch,'selection':'best validation MRR'})
        return result
    finally: rec.close()


def main():
    p=c.epoch_args(c.parser(__doc__))
    p.add_argument('--episodes',type=int,default=100); p.add_argument('--ways',type=int,default=32); p.add_argument('--shots',type=int,default=5); p.add_argument('--queries',type=int,default=3)
    p.add_argument('--hierarchical', action='store_true', help='Two-stage occurrence fusion and symbol set aggregation')
    p.add_argument('--support-counts', type=int, nargs='+', default=[1, 3, 5, 10])
    p.add_argument('--occurrence-epochs', type=int, default=40)
    p.add_argument('--set-epochs', type=int, default=20)
    p.add_argument('--embedding-dimension', type=int, default=256)
    args=p.parse_args(); c.validate_epochs(args)
    if min(args.episodes,args.shots,args.queries)<1 or args.ways<2: p.error('Invalid episode settings')
    if args.hierarchical:
        hierarchical_main(args)
        return
    data=c.initialise(args); groups=make_groups(data)
    if len(groups)<2: raise ValueError('Need at least two classes with two independent reference document groups each')
    c.write_json(args.output/'episode_coverage.json',{'eligible_classes':len(groups),'total_reference_classes':len(data.classes),'eligible_training_rows':sum(len(x) for g in groups.values() for x in g.values()),'note':'Training episodes exclude one-document classes; full validation includes all reference classes. Within each episode, support and query document groups are globally disjoint. One crop per selected class/document group.'})
    results=[{arm:train(data,args,groups,seed,arm) for arm in ('mean_image','mean_joint','attention_joint')} for seed in args.seeds]
    c.summarise(args.output,results)




class HierarchicalSetEncoder(nn.Module):
    def __init__(self, dimension, attention=False):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(dimension, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.rho = nn.Sequential(nn.Linear(dimension, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.attention = nn.Sequential(nn.Linear(dimension, max(8, dimension // 4)), nn.Tanh(), nn.Linear(max(8, dimension // 4), 1)) if attention else None

    def pool(self, vectors, labels, classes):
        h = self.phi(vectors)
        counts = torch.bincount(labels, minlength=classes)
        if len(counts) != classes or (counts == 0).any():
            raise ValueError('Every set must contain at least one occurrence')
        if self.attention is None:
            weights = 1. / counts[labels].to(h.dtype)
        else:
            scores = self.attention(h).squeeze(1)
            maxima = torch.full((classes,), -torch.inf, device=h.device, dtype=h.dtype)
            maxima.scatter_reduce_(0, labels, scores.detach(), reduce='amax', include_self=True)
            exp = (scores - maxima[labels]).exp()
            totals = torch.zeros(classes, device=h.device, dtype=h.dtype).index_add_(0, labels, exp)
            weights = exp / totals[labels]
        pooled = torch.zeros((classes, h.shape[1]), device=h.device, dtype=h.dtype).index_add_(0, labels, h * weights[:, None])
        return F.normalize(self.rho(pooled), dim=1), weights

    def query(self, vectors):
        return F.normalize(self.rho(self.phi(vectors)), dim=1)


def all_reference_groups(data):
    groups = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(data.rows[:data.n]):
        if row['partition'] != 'reference':
            raise ValueError('Reference prefix contains non-reference data')
        groups[int(data.y[i].item())][row['document_component']].append(i)
    return {k: dict(v) for k, v in sorted(groups.items())}


def nested_supports(groups, seed):
    rng = np.random.default_rng(seed)
    return {label: [int(rng.choice(by_doc[doc])) for doc in rng.permutation(sorted(by_doc))] for label, by_doc in sorted(groups.items())}


def context_permutation(n, total, seed):
    rng = np.random.default_rng(seed + 10000)
    return np.concatenate((rng.permutation(n), n + rng.permutation(total - n)))


def encode_occurrences(data, args, seed, arm, directory):
    c.seed_all(seed)
    directory.mkdir(parents=True, exist_ok=False)
    total, n = len(data.rows), data.n
    order = context_permutation(n, total, seed) if arm == 'shuffled' else np.arange(total)
    mt = data.m[data.subset(order)]
    present = mt.ne(0).any(1)
    neighbours = data.x.new_zeros((total, 0))
    no_neighbours = torch.zeros(total, dtype=torch.bool, device=data.device)
    model = ModalityFusionEncoder(data.x.shape[1], mt.shape[1], 0, len(data.classes), 'visual' if arm == 'visual' else 'gated', args.embedding_dimension).to(data.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    weights = torch.bincount(data.y[:n], minlength=len(data.classes)).float().rsqrt()
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(args.occurrence_epochs):
        model.train(); losses = []
        perm = rng.permutation(n)
        for start in range(0, n, args.batch_size):
            ids = data.subset(perm[start:start + args.batch_size])
            keep = torch.as_tensor(np.random.default_rng(seed + epoch * 100000 + start).random(len(ids)) >= args.metadata_dropout, device=data.device)
            mp = present[ids] & keep
            result = model(data.x[ids], mt[ids], neighbours[ids], mp, no_neighbours[ids])
            target = data.y[ids]
            loss = F.cross_entropy(result['logits'], target, weight=weights)
            if arm != 'visual':
                loss = loss + .25 * F.cross_entropy(result['visual_logits'], target, weight=weights)
                if mp.any():
                    loss = loss + .5 * F.cross_entropy(result['metadata_logits'][mp], target[mp], weight=weights)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite occurrence loss')
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        history.append({'epoch': epoch + 1, 'loss': float(np.mean(losses))})
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == args.occurrence_epochs:
            print(f'{seed} occurrence/{arm} epoch={epoch+1} loss={history[-1]["loss"]:.4f}', flush=True)
    model.eval()
    with torch.no_grad():
        parts = [model(data.x[ids], mt[ids], neighbours[ids], present[ids], no_neighbours[ids]) for ids in data.subset(np.arange(total)).split(args.batch_size)]
        keys = [k for k in ('visual', 'metadata', 'combined', 'gate') if k in parts[0]]
        tensors = {k: torch.cat([part[k] for part in parts]).detach() for k in keys}
    if any(not torch.isfinite(v).all() for v in tensors.values()):
        raise ValueError('Non-finite occurrence embeddings')
    np.savez_compressed(directory / 'embeddings.npz', **{k: v.cpu().numpy() for k, v in tensors.items()}, metadata_present=present.cpu().numpy() if arm != 'visual' else np.zeros(total, bool), context_source_row=order if arm != 'visual' else np.full(total, -1))
    c.save(directory / 'model.pt', {'model': model.state_dict(), 'mode': model.mode, 'classes': data.classes, 'dimension': args.embedding_dimension, 'image_dim': data.x.shape[1], 'metadata_dim': mt.shape[1], 'neighbour_dim': 0})
    changed = int((mt != data.m).any(1).sum().item()) if arm == 'shuffled' else 0
    c.write_json(directory / 'training.json', {'history': history, 'changed_metadata_rows': changed, 'reference_updates': args.occurrence_epochs * ((n + args.batch_size - 1) // args.batch_size), 'selection': 'fixed final epoch, reference-only optimisation'})
    return tensors['combined']


def learn_sets(data, vectors, args, seed, arm, episodes, directory):
    c.seed_all(seed)
    directory.mkdir(parents=True, exist_ok=False)
    model = HierarchicalSetEncoder(vectors.shape[1], attention=arm.startswith('attention')).to(data.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    history = []
    for epoch in range(args.set_epochs):
        model.train(); losses = []
        for s, q, sy, qy, k in episodes[epoch]:
            si, qi = data.subset(s), data.subset(q)
            prototypes, _ = model.pool(vectors[si], data.subset(sy), k)
            query = model.query(vectors[qi])
            loss = F.cross_entropy(20 * query @ prototypes.T, data.subset(qy))
            if not torch.isfinite(loss):
                raise ValueError('Non-finite set loss')
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        history.append({'epoch': epoch + 1, 'loss': float(np.mean(losses))})
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == args.set_epochs:
            print(f'{seed} set/{arm} epoch={epoch+1} loss={history[-1]["loss"]:.4f}', flush=True)
    model.eval()
    c.save(directory / 'set_model.pt', {'model': model.state_dict(), 'dimension': vectors.shape[1], 'attention': model.attention is not None})
    c.write_json(directory / 'training.json', {'history': history, 'episode_updates': args.set_epochs * args.episodes, 'selection': 'fixed final epoch, globally document-disjoint reference episodes'})
    return model


def conservative_metrics(scores, targets, candidates, labels):
    if not len(targets) or not len(candidates):
        return None
    targets = targets.to(scores.device)
    candidates = torch.as_tensor(candidates, device=scores.device)
    matches = targets[:, None] == candidates[None, :]
    supported = matches.any(1)
    correct = scores.masked_fill(~matches, -torch.inf).max(1).values
    ranks = (scores >= correct[:, None] - 1e-7).sum(1)
    ranks = torch.where(supported, ranks, 0).cpu().numpy()
    best = scores.max(1, keepdim=True).values
    tied = int(((scores >= best - 1e-7).sum(1) > 1).sum().item())
    labels = np.asarray(labels)
    return {'queries': len(ranks), 'unsupported': int((ranks == 0).sum()), 'top_score_tied_queries': tied, **{f'top_{k}': float(((ranks > 0) & (ranks <= k)).mean()) for k in (1, 5, 10)}, 'mrr': float((1 / np.where(ranks > 0, ranks, np.inf)).mean()), 'macro_top_1': float(np.mean([(ranks[labels == label] == 1).mean() for label in np.unique(labels)]))}


@torch.no_grad()
def evaluate_sets(data, vectors, model, supports, counts, common, directory):
    n = data.n
    classes = list(range(len(data.classes)))
    labels = data.labels[n:]
    q = model.query(vectors[n:]) if model is not None else F.normalize(vectors[n:], dim=1)
    common_queries = np.flatnonzero(np.isin(data.y[n:].cpu().numpy(), common))
    output = {}
    for k in counts:
        selected = [supports[label][:k] for label in classes]
        ids = [i for group in selected for i in group]
        if any(i >= n or i < 0 for i in ids):
            raise ValueError('Non-reference prototype member')
        sy = data.subset([label for label, group in enumerate(selected) for _ in group])
        z = vectors[data.subset(ids)]
        if model is None:
            weights = 1. / torch.bincount(sy, minlength=len(classes))[sy].to(z.dtype)
            pooled = z.new_zeros((len(classes), z.shape[1])).index_add_(0, sy, z * weights[:, None])
            proto = F.normalize(pooled, dim=1)
        else:
            proto, weights = model.pool(z, sy, len(classes))
        if not torch.isfinite(proto).all() or (proto.norm(dim=1) < 1e-8).any():
            raise ValueError('Invalid symbol prototype')
        scores = q @ proto.T
        result = {'all_classes': conservative_metrics(scores, data.y[n:], classes, labels), 'common_cohort_full_gallery': None, 'common_cohort_fixed_gallery': None, 'classes_with_requested_support': sum(len(g) == k for g in selected), 'support_histogram': dict(Counter(str(len(g)) for g in selected))}
        if len(common_queries):
            idx = data.subset(common_queries)
            sublabels = np.asarray(labels)[common_queries]
            result['common_cohort_full_gallery'] = conservative_metrics(scores[idx], data.y[n:][idx], classes, sublabels)
            result['common_cohort_fixed_gallery'] = conservative_metrics(scores[idx][:, data.subset(common)], data.y[n:][idx], common, sublabels)
        folder = directory / f'support-{k}'; folder.mkdir()
        np.savez_compressed(folder / 'symbol_embeddings.npz', vectors=proto.cpu().numpy(), classes=np.asarray(data.classes), support_rows=np.asarray(ids), support_class=sy.cpu().numpy(), weights=weights.cpu().numpy())
        c.write_json(folder / 'metrics.json', result)
        output[str(k)] = result
    np.savez_compressed(directory / 'query_embeddings.npz', vectors=q.cpu().numpy(), rows=np.arange(n, len(data.rows)))
    return output


def hierarchy_aggregate(runs):
    result = {}
    for arm in runs[0]:
        result[arm] = {}
        for k in runs[0][arm]:
            result[arm][k] = {}
            for cohort in ('all_classes', 'common_cohort_full_gallery', 'common_cohort_fixed_gallery'):
                values = [r[arm][k][cohort] for r in runs]
                result[arm][k][cohort] = None if values[0] is None else {key: {'mean': float(np.mean([v[key] for v in values])), 'std': float(np.std([v[key] for v in values], ddof=1 if len(values) > 1 else 0))} for key in ('top_1', 'top_5', 'top_10', 'mrr', 'macro_top_1')}
    return result


def hierarchical_main(args):
    counts = sorted(set(args.support_counts))
    if not counts or min(counts) < 1 or min(args.occurrence_epochs, args.set_epochs, args.embedding_dimension, args.episodes) < 1 or not args.seeds:
        raise ValueError('Invalid hierarchy settings')
    data = c.initialise(args)
    if any(r['partition'] not in ('reference', 'validation') for r in data.rows):
        raise ValueError('Reserved test rows cannot enter the experiment')
    groups = all_reference_groups(data)
    eligible = {k: v for k, v in groups.items() if len(v) >= 2}
    if len(eligible) < 2:
        raise ValueError('At least two classes must span multiple reference documents')
    common = [k for k, v in groups.items() if len(v) >= max(counts)]
    meta_count = int(torch.unique(data.m[:data.n], dim=0).shape[0])
    reference_meta = data.m[:data.n]
    observed = reference_meta.ne(0).any(1)
    observed_distinct = int(torch.unique(reference_meta[observed], dim=0).shape[0]) if observed.any() else 0
    use_metadata = observed_distinct >= 2
    c.write_json(args.output / 'hierarchy_configuration.json', {'status': 'DEVELOPMENT_VALIDATION_ONLY', 'reference': data.n, 'validation': len(data.rows) - data.n, 'reference_classes': len(groups), 'episode_eligible_classes': len(eligible), 'reference_document_counts_by_class': {data.classes[k]: len(v) for k, v in groups.items()}, 'support_counts': counts, 'common_cohort_classes': [data.classes[k] for k in common], 'common_cohort_validation_queries': int(np.isin(data.y[data.n:].cpu().numpy(), common).sum()), 'metadata_distinct_reference_including_missing': meta_count, 'metadata_distinct_observed_reference': observed_distinct, 'metadata_arms_enabled': use_metadata, 'metadata_note': data.info['metadata_note'], 'selection': 'fixed training budgets; no validation-based hyperparameter selection', 'support_rule': 'one randomly selected occurrence per distinct reference document component; nested supports within seed; cap at available components', 'input_matrix_sha256': {'visual_float32': hashlib.sha256(data.x.cpu().numpy().astype('<f4', copy=False).tobytes()).hexdigest(), 'metadata_float32': hashlib.sha256(data.m.cpu().numpy().astype('<f4', copy=False).tobytes()).hexdigest()}, 'scope': 'source document independence, not independently verified artefact independence; label identities used as supervision and grouping only; no reserved test vectors', 'support_count_interpretation': 'Occurrence and set encoders train on the reference partition before retrieval. The support-count sweep changes only the number of examples forming each symbol prototype; it is not a few-shot training or unseen-class evaluation.'})
    labels = data.labels
    with (args.output / 'occurrence_index.jsonl').open('w', encoding='utf-8') as out:
        for i, row in enumerate(data.rows):
            out.write(json.dumps({'row': i, 'sha256': row['sha256'], 'partition': row['partition'], 'symbol': labels[i], 'document_component': row['document_component'], 'source_document': row['source_document'], 'metadata_evidence': {k: row.get(k) for k in c.METADATA_FIELDS}, 'source_record': row}, ensure_ascii=False) + '\n')
    runs = []
    for seed in args.seeds:
        directory = args.output / f'seed-{seed}'; directory.mkdir()
        supports = nested_supports(groups, seed)
        c.write_json(directory / 'support_membership.json', {data.classes[k]: [{'row': i, 'sha256': data.rows[i]['sha256'], 'document_component': data.rows[i]['document_component']} for i in rows] for k, rows in supports.items()})
        rng = np.random.default_rng(seed + 20000)
        episodes = [[episode(eligible, rng, args.ways, int(rng.integers(1, args.shots + 1)), args.queries) for _ in range(args.episodes)] for _ in range(args.set_epochs)]
        vectors = {arm: encode_occurrences(data, args, seed, arm, directory / f'occurrence_{arm}') for arm in (('visual', 'fused', 'shuffled') if use_metadata else ('visual',))}
        arms = [('raw_visual_mean', data.x, False), ('visual_mean', vectors['visual'], False), ('deep_visual', vectors['visual'], True)]
        if use_metadata:
            arms += [('fused_mean', vectors['fused'], False), ('deep_fused', vectors['fused'], True), ('attention_fused', vectors['fused'], True), ('shuffled_mean', vectors['shuffled'], False), ('deep_shuffled', vectors['shuffled'], True), ('attention_shuffled', vectors['shuffled'], True)]
        run = {}
        for arm, z, learned in arms:
            dest = directory / arm
            model = learn_sets(data, z, args, seed, arm, episodes, dest) if learned else None
            if not learned: dest.mkdir()
            run[arm] = evaluate_sets(data, z, model, supports, counts, common, dest)
            print(f'{seed} {arm}: ' + ', '.join(f'{k} support MRR={v["all_classes"]["mrr"]:.4f}' for k, v in run[arm].items()), flush=True)
        runs.append(run)
        c.write_json(directory / 'results.json', run)
    summary = {'status': 'DEVELOPMENT_VALIDATION_ONLY', 'seeds': args.seeds, 'per_seed': runs, 'aggregate': hierarchy_aggregate(runs), 'metadata_arms_skipped': None if use_metadata else 'Fewer than two distinct observed reference metadata vectors', 'primary_comparison': 'all-class gallery, capped support; fixed common-cohort gallery isolates support count for adequately represented classes', 'limitations': ['Source labels are not newly expert-reviewed.', 'MMM metadata represents source writing style, not complete historical context.', 'Unseen classes count as misses in all-class metrics.', 'Same validation queries across seeds; variation is descriptive, not independent dataset replication.', 'Higher-level representations aggregate same-symbol occurrences, not complete inscriptions.', 'Support counts limit prototype membership, not the reference data used to train the encoders; this is not an unseen-class few-shot evaluation.']}
    c.write_json(args.output / 'summary.json', summary)
    with (args.output / 'summary.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out)
        writer.writerow(['method', 'requested_support', 'cohort', 'queries', 'classes_with_requested_support', 'top_1', 'top_5', 'top_10', 'mrr', 'macro_top_1'])
        for arm, budgets in summary['aggregate'].items():
            for count, cohorts in budgets.items():
                for cohort, values in cohorts.items():
                    if values is not None:
                        first = runs[0][arm][count]
                        writer.writerow([arm, count, cohort, first[cohort]['queries'], first['classes_with_requested_support'], *[values[k]['mean'] for k in ('top_1', 'top_5', 'top_10', 'mrr', 'macro_top_1')]])
    print('Hierarchy summary:', args.output / 'summary.json', flush=True)
    return summary


if __name__ == '__main__': main()
