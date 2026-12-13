"""Small soft-gated mixture of experts versus a parameter-matched dense encoder."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import pg_research_common as c


class ExpertEncoder(nn.Module):
    def __init__(self, dim, classes, experts=4):
        super().__init__()
        self.shared=nn.Sequential(nn.Linear(dim,128),nn.GELU())
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,128)) for _ in range(experts)])
        self.router=nn.Linear(128,experts)
        self.head=nn.Linear(128,classes,bias=False)

    def forward(self,x):
        h=self.shared(x); gates=self.router(h).softmax(1)
        z=F.normalize(h+sum(expert(h)*gates[:,i:i+1] for i,expert in enumerate(self.experts)),dim=1)
        return z,20*F.linear(z,F.normalize(self.head.weight,dim=1)),gates


def parameters(model): return sum(p.numel() for p in model.parameters())


def build(data,kind,experts):
    dim=data.x.shape[1]+data.m.shape[1]; k=len(data.classes)
    moe=ExpertEncoder(dim,k,experts)
    if kind=='moe': return moe.to(data.device)
    width=max(1,round((parameters(moe)-128*k-128)/(dim+129)))
    return c.DenseEncoder(dim,k,width).to(data.device)


def step(model,data,batch,args,optimizer,metadata=True):
    _,logits,gates=model(c.features(data,batch,args.metadata_dropout,metadata))
    loss=F.cross_entropy(logits,data.y[batch])
    if gates is not None:
        usage=gates.mean(0); loss=loss+args.balance_penalty*(len(usage)*(usage.square().sum())-1)
    if not torch.isfinite(loss): raise ValueError('Non-finite loss')
    optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    return loss.item()


def train(data,args,seed,arm):
    c.seed_all(seed); rng=torch.Generator().manual_seed(seed)
    model=build(data,arm,args.experts); opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=0.5,patience=args.lr_patience,threshold=args.min_delta,threshold_mode='abs',min_lr=1e-6)
    stopper=c.Stopper(args.patience,args.min_delta); rec=c.Recorder(args.output/f'seed-{seed}'/arm,args)
    ids=np.arange(data.n); weights=c.balanced_weights(data,ids)
    try:
        for epoch in range(1,args.epochs+1):
            model.train(); losses=[]
            for _ in range(args.steps): losses.append(step(model,data,c.sample(data,ids,weights,args.batch_size,rng),args,opt))
            val,proto=c.prototype_eval(model,data); improved,finished=stopper.update(val['mrr'],epoch)
            if not args.fixed_budget: scheduler.step(val['mrr'])
            rec.record(epoch,{'loss':float(np.mean(losses)),'validation':val,'lr':opt.param_groups[0]['lr'],'best_epoch':stopper.epoch})
            rec.checkpoint('latest.pt',model,opt,epoch=epoch,prototypes=proto.cpu(),validation=val,scheduler=scheduler.state_dict())
            if improved: rec.checkpoint('best.pt',model,opt,epoch=epoch,prototypes=proto.cpu(),validation=val,scheduler=scheduler.state_dict())
            print(f'{seed} {arm} epoch={epoch} MRR={val["mrr"]:.4f}',flush=True)
            if finished and not args.fixed_budget: break
        best=torch.load(rec.directory/'best.pt',map_location=data.device,weights_only=True); model.load_state_dict(best['model'])
        result,proto=c.prototype_eval(model,data)
        no_metadata,_=c.prototype_eval(model,data,metadata=False)
        c.write_json(rec.directory/'result.json',{'best':result,'last':val,'without_metadata':no_metadata,'best_epoch':stopper.epoch,'epochs_ran':epoch,'parameters':parameters(model)})
        c.save(rec.directory/'symbol_prototypes.pt',{'classes':data.classes,'vectors':proto.cpu(),'metadata_vocabulary':data.info['metadata_vocabulary']})
        return result
    finally: rec.close()


def main():
    p=c.epoch_args(c.parser(__doc__)); p.add_argument('--experts',type=int,default=4); p.add_argument('--steps',type=int,default=60); p.add_argument('--balance-penalty',type=float,default=0.05)
    args=p.parse_args(); c.validate_epochs(args)
    if args.experts<2 or args.steps<1 or args.balance_penalty<0: p.error('Invalid expert configuration')
    data=c.initialise(args)
    results=[{arm:train(data,args,seed,arm) for arm in ('dense','moe')} for seed in args.seeds]; c.summarise(args.output,results)


if __name__=='__main__': main()
