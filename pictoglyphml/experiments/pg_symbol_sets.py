"""Document-disjoint episodic learning: mean versus attention symbol prototypes."""
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import pg_research_common as c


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
    args=p.parse_args(); c.validate_epochs(args)
    if min(args.episodes,args.shots,args.queries)<1 or args.ways<2: p.error('Invalid episode settings')
    data=c.initialise(args); groups=make_groups(data)
    if len(groups)<2: raise ValueError('Need at least two classes with two independent reference document groups each')
    c.write_json(args.output/'episode_coverage.json',{'eligible_classes':len(groups),'total_reference_classes':len(data.classes),'eligible_training_rows':sum(len(x) for g in groups.values() for x in g.values()),'note':'Training episodes exclude one-document classes; full validation includes all reference classes. Within each episode, support and query document groups are globally disjoint. One crop per selected class/document group.'})
    results=[{arm:train(data,args,groups,seed,arm) for arm in ('mean_image','mean_joint','attention_joint')} for seed in args.seeds]
    c.summarise(args.output,results)


if __name__=='__main__': main()
