"""Test real, shuffled and missing context against an identical image-only encoder."""
import copy
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from pictoglyphml.provenance import development
from . import pg_research_common as c


def shuffled(data,seed):
    rng=np.random.default_rng(seed); result=copy.copy(data); result.m=data.m.clone()
    scripts=np.asarray([r['script'] for r in data.rows]); present=data.m.any(1).cpu().numpy()
    for start,end in ((0,data.n),(data.n,len(data.rows))):
        for script in np.unique(scripts[start:end]):
            ids=np.flatnonzero((scripts[start:end]==script)&present[start:end])+start
            result.m[data.subset(ids)]=data.m[data.subset(rng.permutation(ids))]
    return result


@torch.no_grad()
def query_missing(model,data,proto):
    ids=np.arange(data.n,len(data.rows)); z,_,_=c.encode(model,data,ids,metadata=False)
    return c.metrics(z@proto.T,data.y[data.n:],np.arange(len(data.classes)),data.labels[data.n:])


def train(data,args,seed,arm):
    c.seed_all(seed); rng=torch.Generator().manual_seed(seed); source=shuffled(data,seed+1000) if arm=='shuffled_context' else data; metadata=arm!='image_only'
    model=c.DenseEncoder(data.x.shape[1]+data.m.shape[1],len(data.classes)).to(data.device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.001); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=0.5,patience=args.lr_patience,threshold=args.min_delta,threshold_mode='abs',min_lr=1e-6)
    stopper=c.Stopper(args.patience,args.min_delta); rec=c.Recorder(args.output/f'seed-{seed}'/arm,args)
    ids=np.arange(data.n); weights=c.balanced_weights(source,ids)
    try:
        for epoch in range(1,args.epochs+1):
            model.train(); losses=[]
            for _ in range(args.steps):
                batch=c.sample(source,ids,weights,args.batch_size,rng); _,logits,_=model(c.features(source,batch,args.metadata_dropout,metadata)); loss=F.cross_entropy(logits,source.y[batch])
                if not torch.isfinite(loss): raise ValueError('Non-finite loss')
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(loss.item())
            val,proto=c.prototype_eval(model,source,metadata=metadata); improved,finished=stopper.update(val['mrr'],epoch)
            if not args.fixed_budget: scheduler.step(val['mrr'])
            rec.record(epoch,{'loss':float(np.mean(losses)),'validation':val,'best_epoch':stopper.epoch,'lr':opt.param_groups[0]['lr']})
            rec.checkpoint('latest.pt',model,opt,epoch=epoch,validation=val,prototypes=proto.cpu(),scheduler=scheduler.state_dict())
            if improved: rec.checkpoint('best.pt',model,opt,epoch=epoch,validation=val,prototypes=proto.cpu(),scheduler=scheduler.state_dict())
            print(f'{seed} {arm} epoch={epoch} MRR={val["mrr"]:.4f}',flush=True)
            if finished and not args.fixed_budget: break
        best=torch.load(rec.directory/'best.pt',map_location=data.device,weights_only=True); model.load_state_dict(best['model']); result,proto=c.prototype_eval(model,source,metadata=metadata)
        c.write_json(rec.directory/'result.json',{'best':result,'last':val,'query_metadata_removed':query_missing(model,source,proto),'epochs_ran':epoch,'best_epoch':stopper.epoch,'shuffle_changed_reference_fraction':float((source.m[:data.n]!=data.m[:data.n]).any(1).float().mean().item()),'shuffle_changed_validation_fraction':float((source.m[data.n:]!=data.m[data.n:]).any(1).float().mean().item())})
        c.save(rec.directory/'symbol_prototypes.pt',{'classes':data.classes,'vectors':proto.cpu(),'metadata_vocabulary':data.info['metadata_vocabulary']})
        return result
    finally: rec.close()


def main():
    p=c.epoch_args(c.parser(__doc__)); p.add_argument('--steps',type=int,default=60);args=p.parse_args();c.validate_epochs(args)
    if args.steps<1:p.error('Invalid steps')
    data=c.initialise(args)
    if not data.m[:data.n].any() or not data.m[data.n:].any(): raise ValueError('Need metadata in reference and validation')
    c.write_json(args.output/'protocol.json',{'shuffle':'Permute whole known metadata vectors separately within each script and partition; preserve missing rows and category frequencies. Not a permutation significance test.','missing_context':'Remove metadata only from validation queries, retaining the reference prototypes.','primary':'Same dense architecture and balanced sampling; real versus image-only versus shuffled metadata.'})
    vectors = hashlib.sha256()
    for tensor in (data.x, data.m, data.y):
        array = tensor.detach().cpu().numpy()
        vectors.update(f'{array.dtype}:{array.shape}:'.encode())
        vectors.update(np.ascontiguousarray(array))
    with development.context_ablation(args.output, vectors.hexdigest()):
        results=[{arm:train(data,args,seed,arm) for arm in ('image_only','real_context','shuffled_context')} for seed in args.seeds]; c.summarise(args.output,results)


if __name__=='__main__': main()
