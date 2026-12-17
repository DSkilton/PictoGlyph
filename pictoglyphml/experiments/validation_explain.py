"""Validation-only paired retrieval, field ablations and confusion evidence for trained PyTorch models."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from .research_story import read,sha,dump,verify_bundle
from .observation_downstream import prepare,unit,metrics,supports,FIELDS
from .observation_learning import ModalityFusionEncoder


def run(split,trained,output,device='cuda:0',batch=256):
    split=Path(split);trained=Path(trained);verify_bundle(split);r=read(trained/'summary.json')
    if r['status']!='DEVELOPMENT_VALIDATION_ONLY' or r.get('snapshot_sha256')!=sha(split/'development.json') or r.get('cohort_sha256')!=sha(split/'development.csv'):raise ValueError('Development run must match frozen cohort')
    if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    s=read(split/'development.json')
    with (split/'development.csv').open(newline='',encoding='utf-8') as f:rows,cohort,n,groups,labels,classes,x,m,vocab=prepare(s,list(csv.DictReader(f)))
    out=Path(output);out.mkdir(parents=True,exist_ok=False);reports=[]
    for arm in r['runs']:
        name=arm['arm'];seed=arm['seed'];tag=f'{name}-{seed}'
        if name=='shuffled_context':continue
        state=torch.load(trained/f'{tag}.pt',map_location='cpu',weights_only=True)
        if state['classes']!=classes or state['profile_key']!=s['profile_key'] or [tuple(v) for v in state['vocabulary']]!=vocab:raise ValueError('Checkpoint input mismatch')
        model=ModalityFusionEncoder(state['image_dimension'],state['metadata_dimension'],0,len(classes),state['mode'],state['dimension']).to(device);model.load_state_dict(state['model']);model.eval()
        with np.load(trained/f'{tag}.npz',allow_pickle=False) as z:
            if list(z['observation_ids'].astype(str))!=[c['observation_id'] for c in cohort]:raise ValueError('Learned vector IDs misaligned')
            gallery=unit(z['gallery_embedding'][:n]);saved=unit(z['embedding'][n:]);gates=z['gate'][n:]
        selected=supports(labels,groups,n,classes,seed);k=max(map(int,arm['metrics']));proto=unit([gallery[ids[:k]].mean(0) for ids in selected]);raw=unit([x[ids[:k]].mean(0) for ids in selected]);truth=labels[n:]
        def infer(meta):
            zz=[]
            with torch.no_grad():
                for i in range(0,len(meta),batch):
                    v=torch.tensor(x[n+i:n+i+batch],device=device);mm=torch.tensor(meta[i:i+batch],device=device);present=mm.ne(0).any(1);zz.append(model(v,mm,v.new_zeros((len(v),0)),present,torch.zeros_like(present))['combined'].cpu().numpy())
            return unit(np.concatenate(zz))
        full=infer(m[n:]);
        if not np.allclose(full,saved,atol=5e-5,rtol=5e-4):raise ValueError('Saved and recomputed features differ')
        scores=full@proto.T;raw_scores=x[n:]@raw.T;pred=np.asarray(classes)[scores.argmax(1)];rank=np.argsort(-scores,axis=1,kind='stable');ablations=[]
        if name!='learned_visual':
            for field in ('ALL_CONTEXT',*FIELDS):
                cols=[i for i,(f,_) in enumerate(vocab) if field=='ALL_CONTEXT' or f==field]
                if not cols:continue
                meta=m[n:].copy();present=meta[:,cols].any(1);meta[:,cols]=0
                if not present.any():continue
                changed=infer(meta)@proto.T;before=metrics(scores[present],truth[present],classes);after=metrics(changed[present],truth[present],classes);ablations.append({'field':field,'affected':int(present.sum()),'mrr_full':before['mrr'],'mrr_masked':after['mrr'],'delta_mrr':before['mrr']-after['mrr'],'changed_top1':float((pred[present]!=np.asarray(classes)[changed[present].argmax(1)]).mean())})
        with (out/f'{tag}-validation.csv').open('x',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['observation_id','group','actual','prediction','top5','cosine','gate_mean','supported']);w.writerows((c['observation_id'],c['group'],str(a),str(p),'|'.join(np.asarray(classes)[order[:5]]),float(sc.max()),float(np.mean(g)),bool(a in classes)) for c,a,p,order,sc,g in zip(cohort[n:],truth,pred,rank,scores,gates))
        perclass=[{'label':str(label),'queries':int((truth==label).sum()),**metrics(scores[truth==label],truth[truth==label],classes)} for label in sorted(set(truth))]
        reports.append({'arm':name,'seed':seed,'support':k,'full':metrics(scores,truth,classes),'raw':metrics(raw_scores,truth,classes),'per_class':perclass,'field_ablation':ablations,'checkpoint_sha256':sha(trained/f'{tag}.pt')})
    report={'status':'VALIDATION_EXPLAINABILITY','cohort_sha256':sha(split/'development.csv'),'run_summary_sha256':sha(trained/'summary.json'),'results':reports,'note':'Query-side masking with fixed reference gallery measures sensitivity, not causality; gate weights are not feature attribution. No test data accessed.'};dump(out/'summary.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--split',type=Path,required=True);p.add_argument('--trained',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args();print(json.dumps(run(a.split,a.trained,a.output,a.device),indent=2))
if __name__=='__main__':main()
