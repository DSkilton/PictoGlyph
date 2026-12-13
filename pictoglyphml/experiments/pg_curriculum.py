"""Matched-update curriculum pilot with reference-only difficulty estimates."""
import numpy as np
import torch
from torch.nn import functional as F
from . import pg_research_common as c


def difficulty(data):
    """Distance from same-class centroid excluding the current document component."""
    y=data.y[:data.n].cpu().numpy(); x=data.x[:data.n].cpu().numpy()
    sums=np.zeros((len(data.classes),x.shape[1]),np.float32); np.add.at(sums,y,x)
    group_sums={}
    for i,row in enumerate(data.rows[:data.n]):
        key=(int(y[i]),row['document_component'])
        if key not in group_sums: group_sums[key]=np.zeros(x.shape[1],np.float32)
        group_sums[key]+=x[i]
    dist=np.full(data.n,np.nan,np.float32)
    for i,row in enumerate(data.rows[:data.n]):
        v=sums[y[i]]-group_sums[(int(y[i]),row['document_component'])]; norm=np.linalg.norm(v)
        if norm>1e-6: dist[i]=1-np.dot(x[i],v/norm)
    return dist


def schedule(data,dist,seed,arm,stages):
    rng=np.random.default_rng(seed); y=data.y[:data.n].cpu().numpy(); orders=[]
    for cls in range(len(data.classes)):
        ids=np.flatnonzero(y==cls); ids=rng.permutation(ids)
        if arm in ('easy_to_hard','hard_to_easy'):
            vals=dist[ids]; vals=np.where(np.isfinite(vals),vals,np.inf if arm=='easy_to_hard' else -np.inf)
            ids=ids[np.argsort(vals if arm=='easy_to_hard' else -vals,kind='stable')]
        orders.append(ids)
    return [np.sort(np.concatenate([ids[:len(ids) if arm=='all_mixed' else max(1,int(np.ceil(len(ids)*stage/stages)))] for ids in orders])) for stage in range(1,stages+1)]


def train(data,args,dist,seed,arm):
    c.seed_all(seed); rng=torch.Generator().manual_seed(seed)
    model=c.DenseEncoder(data.x.shape[1]+data.m.shape[1],len(data.classes)).to(data.device); opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.001)
    rec=c.Recorder(args.output/f'seed-{seed}'/arm,args); best=-1.; best_epoch=0; epoch=0
    pools=schedule(data,dist,seed,arm,args.stages)
    c.write_json(rec.directory/'curriculum.json',[{'stage':i+1,'rows':len(pool),'sha256':[data.rows[j]['sha256'] for j in pool]} for i,pool in enumerate(pools)])
    try:
        for stage,ids in enumerate(pools,1):
            weights=c.balanced_weights(data,ids)
            for _ in range(args.epochs_per_stage):
                epoch+=1; model.train(); losses=[]
                for _ in range(args.steps):
                    batch=c.sample(data,ids,weights,args.batch_size,rng); _,logits,_=model(c.features(data,batch,args.metadata_dropout)); loss=F.cross_entropy(logits,data.y[batch])
                    if not torch.isfinite(loss): raise ValueError('Non-finite loss')
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(loss.item())
                val,proto=c.prototype_eval(model,data)
                rec.record(epoch,{'stage':stage,'pool_size':len(ids),'optimizer_updates':epoch*args.steps,'loss':float(np.mean(losses)),'validation':val})
                rec.checkpoint('latest.pt',model,opt,epoch=epoch,stage=stage,validation=val,prototypes=proto.cpu())
                if val['mrr']>best:
                    best=val['mrr']; best_epoch=epoch; rec.checkpoint('best.pt',model,opt,epoch=epoch,stage=stage,validation=val,prototypes=proto.cpu())
                print(f'{seed} {arm} stage={stage} epoch={epoch} MRR={val["mrr"]:.4f}',flush=True)
        c.write_json(rec.directory/'result.json',{'fixed_budget_endpoint':val,'best_validation_mrr':best,'best_epoch':best_epoch,'optimizer_updates':epoch*args.steps})
        return val
    finally: rec.close()


def main():
    p=c.parser(__doc__); p.add_argument('--stages',type=int,default=4); p.add_argument('--epochs-per-stage',type=int,default=8); p.add_argument('--steps',type=int,default=50)
    args=p.parse_args()
    if min(args.stages,args.epochs_per_stage,args.steps)<1: p.error('Invalid schedule')
    data=c.initialise(args); dist=difficulty(data)
    if not np.isfinite(dist).any(): raise ValueError('No independent-document difficulty estimates')
    c.write_json(args.output/'difficulty.json',{'definition':'one minus cosine to same-symbol reference centroid excluding current document component; class-relative ordering; unavailable examples last for both directional arms','measured':int(np.isfinite(dist).sum()),'unavailable':int((~np.isfinite(dist)).sum()),'note':'No validation labels or test vectors used; proxy measures visual typicality, not archaeological difficulty. Full reference prototypes are refreshed for all arms during validation.'})
    results=[{arm:train(data,args,dist,seed,arm) for arm in ('all_mixed','random_progressive','easy_to_hard','hard_to_easy')} for seed in args.seeds]; c.summarise(args.output,results)


if __name__=='__main__': main()
