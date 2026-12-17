"""Development-only sign learning on approved cached observation crops; reuse ModalityFusionEncoder."""
from __future__ import annotations
import argparse, csv, hashlib, json, copy
from contextlib import nullcontext
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .observation_learning import ModalityFusionEncoder

FIELDS=('style','material','region','period','site','script','language','chronology')
MISSING={'','unknown','uncertain','none','null','n/a','?','-','not recorded'}


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def metadata(row):
    result={}
    for field in FIELDS:
        values={str(a['value']).strip().casefold() for a in row.get('metadata_assertions',[]) if a.get('field')==field and a.get('status') in ('SOURCE_RECORDED','VERIFIED') and a.get('scope') in ('SOURCE_RECORD','OBSERVATION') and isinstance(a.get('value'),(str,int,float))}-MISSING
        if len(values)==1: result[field]=next(iter(values))
    return result


def unit(x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=2 or not np.isfinite(x).all() or np.any(np.linalg.norm(x,axis=1)==0): raise ValueError('Expected finite nonzero vectors')
    return x/np.linalg.norm(x,axis=1,keepdims=True)


def prepare(snapshot, cohort):
    if not str(snapshot.get('profile_key','')).strip(): raise ValueError('Pinned vector profile required')
    lookup={str(r['id']):r for r in snapshot['records']}
    if len(lookup)!=len(snapshot['records']): raise ValueError('Duplicate observation IDs')
    if not cohort or len({r['observation_id'] for r in cohort})!=len(cohort): raise ValueError('Unique cohort rows required')
    required=('observation_id','revision','partition','group','label','reviewer','evidence')
    if any(not all(str(r.get(k,'')).strip() for k in required) for r in cohort): raise ValueError('Incomplete reviewed cohort')
    if set(r['partition'] for r in cohort)!={'reference','validation'}: raise ValueError('Development only; no test records')
    cohort=sorted(cohort,key=lambda r:(r['partition']!='reference',r['observation_id']))
    rows=[lookup[r['observation_id']] for r in cohort]
    if any(str(r['revision'])!=c['revision'] for r,c in zip(rows,cohort)): raise ValueError('Revision mismatch')
    n=sum(r['partition']=='reference' for r in cohort)
    groups=np.array([r['group'] for r in cohort]); labels=np.array([r['label'] for r in cohort]);
    if set(groups[:n])&set(groups[n:]): raise ValueError('Group leakage')
    for key in ('source_sha256','crop_sha256'):
        hashes=[str(r[key]) for r in rows]
        if any(len(h)!=64 or any(c not in '0123456789abcdef' for c in h) for h in hashes) or set(hashes[:n])&set(hashes[n:]): raise ValueError('Invalid or cross-partition hash: '+key)
        if key=='crop_sha256' and len(set(hashes))!=len(hashes): raise ValueError('Duplicate crops must be resolved before training')
    classes=sorted(set(map(str,labels[:n])));
    if len(classes)<2 or not set(classes)&set(labels[n:]): raise ValueError('Need reference classes represented in validation')
    x=unit([r['vector'] for r in rows]); contexts=[metadata(r) for r in rows]; vocab=sorted({(f,v) for r in contexts[:n] for f,v in r.items()}); m=np.asarray([[r.get(f)==v for f,v in vocab] for r in contexts],np.float32)
    return rows,cohort,n,groups,labels,classes,x,m,vocab


def metrics(scores, labels, classes):
    order=np.argsort(-scores,axis=1,kind='stable'); match=np.asarray(classes)[order]==labels[:,None]; supported=match.any(1); ranks=np.where(supported,match.argmax(1)+1,np.inf); hits=ranks==1
    return {'queries':len(labels),'unsupported':int((~supported).sum()),'top1':float(hits.mean()),'top5':float((ranks<=5).mean()),'top10':float((ranks<=10).mean()),'mrr':float((1/ranks).mean()),'macro_top1':float(np.mean([hits[labels==k].mean() for k in set(labels)]))}


def supports(labels,groups,n,classes,seed):
    rng=np.random.default_rng(seed); out=[]
    for label in classes:
        by_group=defaultdict(list)
        for i in np.flatnonzero(labels[:n]==label): by_group[groups[i]].append(i)
        out.append([int(rng.choice(by_group[g])) for g in rng.permutation(sorted(by_group))])
    return out


def evaluate(z,n,labels,classes,selected,counts):
    return {str(k):metrics(z[n:]@unit([z[s[:k]].mean(0) for s in selected]).T,labels[n:],classes) for k in counts}


def make_optimizer(name, parameters, lr):
    if name=="adamw": return torch.optim.AdamW(parameters,lr=lr,weight_decay=.01)
    if name=="adam": return torch.optim.Adam(parameters,lr=lr,weight_decay=.01)
    if name=="sgd": return torch.optim.SGD(parameters,lr=lr,weight_decay=.01)
    if name=="momentum": return torch.optim.SGD(parameters,lr=lr,momentum=.9,weight_decay=.01)
    if name=="rmsprop": return torch.optim.RMSprop(parameters,lr=lr,weight_decay=.01)
    raise ValueError("Unsupported optimiser")


def run(snapshot,cohort,out,seeds=(17,42,73),epochs=40,batch=128,dimension=256,lr=.001,device='cpu',counts=(1,3,5,10),augmented=None, tensorboard=False, patience=8, arms=('learned_visual','learned_fused','shuffled_context'),optimizer='adamw'):
    if str(device).startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable; explicitly select cpu if intended')
    if patience<1: raise ValueError('Positive patience required')
    if tensorboard:
        from torch.utils.tensorboard import SummaryWriter
    rows,cohort,n,groups,labels,classes,x,m,vocab=prepare(snapshot,cohort)
    if epochs<1 or batch<1 or dimension<1 or lr<=0: raise ValueError('Invalid training configuration')
    if not vocab and any(arm!='learned_visual' for arm in arms): raise ValueError('No reference-fitted verified contextual fields; do not run fused arms')
    if augmented is not None:
        aug=unit(augmented['vectors']); parents=np.asarray(augmented['parent_crop_sha256']).astype(str)
        if not len(aug) or len(aug)!=len(parents) or aug.shape[1]!=x.shape[1] or not set(parents)<=set(r['crop_sha256'] for r in rows[:n]): raise ValueError('Augmentation must be matched to reference crops only')
        aug_by=defaultdict(list)
        for p,v in zip(parents,aug): aug_by[p].append(v)
    else: aug_by={}
    out=Path(out); out.mkdir(parents=True,exist_ok=False); X=torch.tensor(x); M=torch.tensor(m); class_index={v:i for i,v in enumerate(classes)}; y=torch.tensor([class_index.get(v,-1) for v in labels]); weights=torch.bincount(y[:n],minlength=len(classes)).float().rsqrt().to(device); runs=[]; raw=[]
    for seed in seeds:
        selected=supports(labels,groups,n,classes,seed); raw.append({'seed':seed,'metrics':evaluate(x,n,labels,classes,selected,counts)})
        for arm in arms:
            if arm not in ('learned_visual','learned_fused','shuffled_context','direct_fusion'): raise ValueError('Unknown arm')
            torch.manual_seed(seed); rng=np.random.default_rng(seed); arng=np.random.default_rng(seed+30000); drng=np.random.default_rng(seed+60000); fused=arm!='learned_visual'; gated=arm in ('learned_fused','shuffled_context'); mt=M
            if arm=='shuffled_context':
                srng=np.random.default_rng(seed+10000); mt=M[np.concatenate((srng.permutation(n),n+srng.permutation(len(rows)-n)))]
            model=ModalityFusionEncoder(x.shape[1],m.shape[1],0,len(classes),'gated' if gated else 'direct' if fused else 'visual',dimension).to(device); opt=make_optimizer(optimizer,model.parameters(),lr); history=[]; tag=f'{arm}-{seed}'; best=-1.; best_epoch=0; best_state=None; stale=0; scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=max(1,patience//3)); writer=SummaryWriter(str(out/'tensorboard'/tag)) if tensorboard else None
            def forward(v,meta,present): return model(v,meta,v.new_zeros((len(v),0)),present,torch.zeros_like(present))
            def loss(result,target,present):
                value=F.cross_entropy(result['logits'],target,weight=weights)
                if gated:
                    value=value+.25*F.cross_entropy(result['visual_logits'],target,weight=weights)
                    if present.any(): value=value+.5*F.cross_entropy(result['metadata_logits'][present],target[present],weight=weights)
                return value
            def infer(V, metadata):
                model.eval()
                with torch.no_grad():
                    zzs=[]; ggs=[]
                    for i in range(0,len(V),batch):
                        meta=metadata[i:i+batch].to(device); r=forward(V[i:i+batch].to(device),meta,meta.ne(0).any(1)); zzs.append(r['combined'].cpu().numpy())
                        if gated: ggs.append(r['gate'].cpu().numpy())
                    zz=unit(np.concatenate(zzs)); gg=np.concatenate(ggs) if gated else np.zeros((len(zz),1),np.float32)
                return zz,gg
            for epoch in range(epochs):
                model.train(); order=rng.permutation(n); vals=[]; aug_count=0
                for start in range(0,n,batch):
                    ids=order[start:start+batch]; v=X[ids].to(device); meta=mt[ids].to(device); present=meta.ne(0).any(1)&torch.as_tensor(drng.random(len(ids))>=.15,device=device); left=forward(v,meta,present); objective=loss(left,y[ids].to(device),present); consistency=objective.new_zeros(())
                    if augmented is not None:
                        view=v.clone(); mask=[]
                        for j,i in enumerate(ids):
                            candidates=aug_by.get(rows[i]['crop_sha256'],[])
                            if len(candidates): view[j]=torch.as_tensor(candidates[arng.integers(len(candidates))],device=device); mask.append(j)
                        right=forward(view,meta,present); objective=(objective+loss(right,y[ids].to(device),present))/2
                        if mask: consistency=(1-F.cosine_similarity(left['combined'][mask],right['combined'][mask],dim=1)).mean(); aug_count+=len(mask)
                    objective=objective+.5*consistency
                    if not torch.isfinite(objective): raise ValueError('Nonfinite objective')
                    opt.zero_grad(set_to_none=True); objective.backward(); opt.step(); vals.append((float(objective.detach()),len(ids)))
                z,_=infer(X,mt); val=evaluate(z,n,labels,classes,selected,(max(counts),))[str(max(counts))]; score=val['mrr']; train_loss=sum(v*k for v,k in vals)/n
                history.append({'epoch':epoch+1,'loss':train_loss,'validation_mrr':score,'validation':val,'lr':opt.param_groups[0]['lr'],'augmented_parents':aug_count})
                scheduler.step(score)
                if writer:
                    writer.add_scalar('loss/train',train_loss,epoch+1); writer.add_scalar('retrieval/validation_mrr',score,epoch+1); writer.add_scalar('learning_rate',opt.param_groups[0]['lr'],epoch+1)
                if score>best+1e-6:
                    best=score; best_epoch=epoch+1; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; torch.save(best_state,out/f'{tag}-best.checkpoint')
                else: stale+=1
                print(f'{tag} epoch {epoch+1}: train loss={train_loss:.4f}, validation MRR={score:.4f}',flush=True)
                if stale>=patience: break
            if writer: writer.close()
            model.load_state_dict(best_state); z,gates=infer(X,mt)
            tag=f'{arm}-{seed}'; gallery_metrics=None
            if augmented is not None:
                gz=z.copy()
                view_vectors=[]; view_owners=[]
                for i in range(n):
                    for candidate in aug_by.get(rows[i]['crop_sha256'],[]):
                        view_vectors.append(candidate); view_owners.append(i)
                if view_vectors:
                    az,_=infer(torch.tensor(np.asarray(view_vectors)),mt[view_owners]); sums=z[:n].copy()
                    np.add.at(sums,view_owners,az)
                    gz[:n]=unit(sums)
                gallery_metrics=evaluate(gz,n,labels,classes,selected,counts)
            gallery=gz if augmented is not None else z
            # Preserve the exact largest-support prototypes used for validation retrieval.
            k=max(counts); prototype_indices=[indices[:k] for indices in selected]
            prototypes=unit([gallery[indices].mean(0) for indices in prototype_indices]); context_json=np.asarray([json.dumps(metadata(row),ensure_ascii=False,sort_keys=True) for row in rows])
            np.savez_compressed(out/f'{tag}.npz',observation_ids=np.asarray([r['observation_id'] for r in cohort]),embedding=z,gallery_embedding=gallery,gate=gates,labels=labels,partition=np.asarray([r['partition'] for r in cohort]),context_json=context_json,prototype_embedding=prototypes,prototype_labels=np.asarray(classes),prototype_support=np.asarray([len(indices) for indices in prototype_indices])); torch.save({'model':model.state_dict(),'vocabulary':vocab,'classes':classes,'dimension':dimension,'image_dimension':x.shape[1],'metadata_dimension':m.shape[1],'mode':model.mode,'profile_key':snapshot['profile_key']},out/f'{tag}.pt'); runs.append({'arm':arm,'seed':seed,'history':history,'best_epoch':best_epoch,'metrics':evaluate(z,n,labels,classes,selected,counts),'pooled_gallery_metrics':gallery_metrics})
    return {'status':'DEVELOPMENT_VALIDATION_ONLY','reference':n,'validation':len(rows)-n,'classes':len(classes),'metadata_vocabulary':vocab,'augmentation': 'matched_cached_reference_views' if augmented is not None else 'none','architecture':'existing ModalityFusionEncoder','support_rule':'one sampled occurrence per distinct reference document; equal-weight mean, normalized','selection':'best validation MRR; early stopping; no reserved test','device':str(device),'tensorboard':tensorboard,'seeds':list(seeds),'epochs':epochs,'learning_rate':lr,'optimizer':optimizer,'raw_crop':raw,'runs':runs}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot','cohort','approval','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--augmentation',type=Path); p.add_argument('--epochs',type=int,default=40); p.add_argument('--device',default='cuda'); p.add_argument('--tensorboard',action='store_true'); p.add_argument('--patience',type=int,default=8); p.add_argument('--arms',nargs='+',default=['learned_visual','learned_fused','shuffled_context']); p.add_argument('--optimizer',choices=['adamw','adam','sgd','momentum','rmsprop'],default='adamw'); p.add_argument('--lr',type=float,default=.001); p.add_argument('--threads',type=int,default=4); a=p.parse_args(); torch.set_num_threads(a.threads)
    approval=json.loads(a.approval.read_text()); hashes={k+'_sha256':sha(getattr(a,k)) for k in ('snapshot','cohort')}; hashes['augmentation_sha256']=sha(a.augmentation) if a.augmentation else None
    if approval.get('training_approved') is not True or approval.get('reserved_test_excluded') is not True or approval.get('groups_reviewed') is not True or not str(approval.get('reviewer','')).strip() or not str(approval.get('evidence','')).strip() or any(approval.get(k)!=v for k,v in hashes.items()): raise ValueError('Explicit reviewed training rights, grouping, reserved-test exclusion and exact input hashes required')
    with a.cohort.open(encoding='utf-8-sig',newline='') as f: cohort=list(csv.DictReader(f))
    augmented=None
    if a.augmentation:
        with np.load(a.augmentation,allow_pickle=False) as d: augmented={k:d[k] for k in ('vectors','parent_crop_sha256')}
    report=run(json.loads(a.snapshot.read_text()),cohort,a.output,epochs=a.epochs,device=a.device,augmented=augmented,tensorboard=a.tensorboard,patience=a.patience,arms=a.arms,optimizer=a.optimizer,lr=a.lr); report.update(hashes,approval_sha256=sha(a.approval))
    with (a.output/'summary.json').open('x') as f: json.dump(report,f,indent=2,allow_nan=False)
    print(a.output/'summary.json',flush=True)

if __name__=='__main__': main()
