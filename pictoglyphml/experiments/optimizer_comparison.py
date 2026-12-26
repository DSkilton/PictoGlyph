"""Development-only optimiser comparison on explicitly approved cached features."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GRIDS={'adam':[.0003,.001,.003], 'adamw':[.0003,.001,.003], 'sgd':[.01,.03,.1], 'momentum':[.01,.03,.1], 'rmsprop':[.0001,.0003,.001]}


def optimiser(name, params, lr, decay):
    if name=='adam': return torch.optim.Adam(params,lr=lr,weight_decay=decay)
    if name=='adamw': return torch.optim.AdamW(params,lr=lr,weight_decay=decay)
    if name=='rmsprop': return torch.optim.RMSprop(params,lr=lr,weight_decay=decay)
    return torch.optim.SGD(params,lr=lr,weight_decay=decay,momentum=.9 if name=='momentum' else 0)


def run(x, labels, groups, split, seeds=(17,42,73), epochs=20, batch=128, hidden=256, decay=.01, grids=None):
    grids=GRIDS if grids is None else grids
    x=np.asarray(x,dtype=np.float32); labels=np.asarray(labels).astype(str); groups=np.asarray(groups).astype(str); split=np.asarray(split).astype(str)
    if x.ndim!=2 or len(x)!=len(labels) or len(x)!=len(groups) or len(x)!=len(split) or not np.isfinite(x).all() or np.any(np.linalg.norm(x,axis=1)==0): raise ValueError('Invalid feature arrays')
    if set(split)!={'reference','validation'} or any(not g.strip() for g in groups): raise ValueError('Development only: reference and validation groups required')
    tr=np.flatnonzero(split=='reference'); va=np.flatnonzero(split=='validation')
    if set(groups[tr]) & set(groups[va]): raise ValueError('Group leakage')
    classes=sorted(set(labels[tr])); mapping={c:i for i,c in enumerate(classes)}
    if len(classes)<2 or any(c not in mapping for c in labels[va]): raise ValueError('At least two classes and supported validation labels required')
    y=torch.tensor([mapping[c] for c in labels]); X=F.normalize(torch.from_numpy(x),dim=1); results=[]
    for name,lrs in grids.items():
        if name not in GRIDS: raise ValueError('Unknown optimiser')
        for lr in lrs:
            for seed in seeds:
                torch.manual_seed(seed); rng=np.random.default_rng(seed); model=nn.Sequential(nn.Linear(X.shape[1],hidden),nn.GELU(),nn.Linear(hidden,hidden)); head=nn.Linear(hidden,len(classes)); opt=optimiser(name,list(model.parameters())+list(head.parameters()),lr,decay); history=[]; start=time.perf_counter()
                for epoch in range(epochs):
                    model.train(); head.train(); losses=[]; order=rng.permutation(tr)
                    for offset in range(0,len(order),batch):
                        ids=order[offset:offset+batch]; loss=F.cross_entropy(head(F.normalize(model(X[ids]),dim=1)),y[ids]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append((float(loss.detach()),len(ids)))
                    with torch.no_grad():
                        model.eval(); head.eval(); z=F.normalize(model(X),dim=1); vl=float(F.cross_entropy(head(z[va]),y[va])); scores=z[va]@z[tr].T; order=torch.argsort(scores,descending=True,stable=True); relevant=y[tr][order]==y[va,None]; ranks=relevant.int().argmax(1)+1; hit=ranks==1
                        vals={'top1':float(hit.float().mean()),'top5':float((ranks<=5).float().mean()),'mrr':float((1/ranks.float()).mean()),'macro_top1':float(torch.stack([hit[y[va]==c].float().mean() for c in y[va].unique()]).mean())}
                    history.append({'epoch':epoch+1,'train_loss':sum(v*n for v,n in losses)/len(tr),'validation_loss':vl,**vals})
                if not all(np.isfinite(v) for h in history for v in h.values()): raise ValueError('Nonfinite training history')
                results.append({'optimizer':name,'lr':lr,'seed':seed,'weight_decay':decay,'seconds':time.perf_counter()-start,'history':history,'final':history[-1]})
    selection={}
    for name,lrs in grids.items():
        candidates=[{'lr':lr,'mean_mrr':float(np.mean([r['final']['mrr'] for r in results if r['optimizer']==name and r['lr']==lr])),'sd_mrr':float(np.std([r['final']['mrr'] for r in results if r['optimizer']==name and r['lr']==lr],ddof=1)) if len(seeds)>1 else None} for lr in lrs]
        selection[name]=max(candidates,key=lambda a:(a['mean_mrr'],-a['lr']))
    return {'status':'DEVELOPMENT_ONLY','reference':len(tr),'validation':len(va),'architecture':[x.shape[1],hidden,hidden,len(classes)],'epochs':epochs,'batch':batch,'selection':'mean final validation MRR across seeds; no test access','selected':selection,'runs':results,'torch_version':torch.__version__,'numpy_version':np.__version__}


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,required=True); p.add_argument('--approval',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--epochs',type=int,default=20); p.add_argument('--threads',type=int,default=4); a=p.parse_args(); torch.set_num_threads(a.threads)
    approval=json.loads(a.approval.read_text()); digest=sha(a.input)
    if approval.get('training_approved') is not True or approval.get('input_sha256')!=digest or not str(approval.get('reviewer','')).strip() or not str(approval.get('evidence','')).strip(): raise ValueError('Exact input requires explicit training approval and evidence')
    if a.epochs<1 or a.output.exists(): raise ValueError('Positive epochs and fresh output required')
    with np.load(a.input,allow_pickle=False) as d:
        for name in ('source_sha256','crop_sha256'):
            hashes=d[name].astype(str); part=d['split'].astype(str)
            if len(hashes)!=len(part) or any(len(h)!=64 or any(c not in '0123456789abcdef' for c in h) for h in hashes) or set(hashes[part=='reference'])&set(hashes[part=='validation']): raise ValueError('Invalid hashes or exact-byte leakage: '+name)
        result=run(d['features'],d['labels'],d['groups'],d['split'],epochs=a.epochs)
    result.update(input_sha256=digest,approval_sha256=sha(a.approval)); a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(result,f,indent=2)
    print(json.dumps(result['selected'],indent=2))

if __name__=='__main__': main()
