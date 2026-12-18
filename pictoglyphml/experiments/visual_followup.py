"""Frozen weighted CNN development geometry and optional independent image holdout."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize
from torch.nn import functional as F
from torch.utils.data import DataLoader

from pictoglyphml.experiments.lire_followup import read_json, write_json, write_csv
from pictoglyphml.evaluation.extension import core, folds
from pictoglyphml.models import visual
from pictoglyphml.models.visual import GlyphCNN
from pictoglyphml.training.runtime.cache import ImageCache
from pictoglyphml.training.visual_research.data import GlyphDataset, image_path
from pictoglyphml.training.extended.data import load_context, value


def inventory(root,plan):
    manifest,rows=core.manifest(root)
    evidence=read_json(plan/'plan.json')
    assignments={r['group']:int(r['fold']) for r in core.read_csv(plan/'folds.csv')}
    if evidence['manifest_sha256']!=core.digest(manifest) or evidence['folds_sha256']!=core.digest(plan/'folds.csv') or evidence['test_evaluated'] is not False or evidence['fold_count']!=5 or set(assignments)!={r['group'] for r in rows}:
        raise ValueError('Frozen plan mismatch')
    return manifest,rows,assignments,evidence


def freeze(root,plan,cv,output):
    manifest,rows,assignments,evidence=inventory(root,plan)
    config=read_json(cv/'configuration.json')
    if config['manifest_sha256']!=core.digest(manifest) or config['plan_sha256']!=evidence['folds_sha256'] or config['epochs']!=10 or config['test_evaluated'] is not False:
        raise ValueError('Expected original ten-epoch CV evidence')
    jobs=[]
    for fold in range(1,6):
        folder=cv/f'fold-{fold}-weighted'; result=read_json(folder/'result.json'); checkpoint=folder/'final.pt'
        if result['checkpoint_sha256']!=core.digest(checkpoint) or result['test_evaluated'] is not False: raise ValueError('Checkpoint mismatch')
        validation=[r for r in rows if assignments[r['group']]==fold]
        pred=core.read_csv(folder/'predictions.csv')
        if [(r['id'],r['label'],r['group']) for r in pred]!=[(r['id'],r['label'],r['group']) for r in validation]: raise ValueError('Fold validation identity mismatch')
        jobs.append({'fold':fold,'checkpoint':str(checkpoint.resolve()),'checkpoint_sha256':core.digest(checkpoint),'result_sha256':core.digest(folder/'result.json'),'predictions_sha256':core.digest(folder/'predictions.csv')})
    report={'manifest_sha256':core.digest(manifest),'folds_sha256':evidence['folds_sha256'],'model_sha256':core.digest(Path(visual.__file__)),'implementation_sha256':core.digest(Path(__file__)),'jobs':jobs,'selection':'Fixed ten-epoch weighted CNN ensemble: equal mean class probabilities across five development folds, absent classes zero. No holdout-based selection. Fold 1 fixed for geometry.','test_evaluated':False}
    write_json(output,report); return report


def model_for(job,rows,assignments,device):
    checkpoint=Path(job['checkpoint'])
    if core.digest(checkpoint)!=job['checkpoint_sha256']: raise ValueError('Checkpoint changed')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    classes={v:i for i,v in enumerate(sorted({r['label'] for r in rows if assignments[r['group']]!=job['fold']}))}
    if state['classes']!=classes or state['mode']!='weighted' or state['epochs']!=10 or state['size']!=96 or state['embedding']!=128: raise ValueError('Unexpected model architecture or vocabulary')
    model=GlyphCNN(len(classes),128).to(device); model.load_state_dict(state['model'],strict=True); model.eval()
    return model,classes


def select(rows,n,seed):
    rng=np.random.default_rng(seed); return [rows[i] for i in sorted(rng.choice(len(rows),min(n,len(rows)),replace=False))]


def metadata_vectors(reference,query,context):
    fields=('material','representation','region','period','date_start','date_end')
    vocab={f:sorted({value(context.get(r['id'],{}),f) for r in reference}-{''}) for f in fields}
    fields=[f for f in fields if len({value(context.get(r['id'],{}),f) for r in reference})>1 and vocab[f]]
    if not fields: return None,[]
    parts=[]
    for f in fields:
        lookup={v:i+2 for i,v in enumerate(vocab[f])}; labels=[value(context.get(r['id'],{}),f) for r in reference+query]
        block=np.zeros((len(labels),len(lookup)+2),dtype=np.float32); block[np.arange(len(labels)),[lookup.get(v,1) if v else 0 for v in labels]]=1; parts.append(block)
    return normalize(np.concatenate(parts,axis=1)),fields


def retrieval(matrix,reference,query,name):
    n=len(reference); labels=np.array([r['label'] for r in reference]); targets=np.array([r['label'] for r in query]); rows=[]
    for start in range(0,len(query),128):
        scores=matrix[n+start:n+start+128]@matrix[:n].T
        for j,score in enumerate(scores):
            i=start+j; order=np.argsort(-score,kind='stable'); match=np.flatnonzero(labels[order]==targets[i]); rank=int(match[0]+1) if len(match) else 0
            rows.append({'representation':name,'id':query[i]['id'],'group':query[i]['group'],'label':query[i]['label'],'rank':rank,'nearest_id':reference[int(order[0])]['id'],'similarity':float(score[order[0]])})
    return rows


def replay_folds(cache,rows,assignments,plan,device):
    results=[]
    for job in plan['jobs']:
        model,classes=model_for(job,rows,assignments,device)
        folder=Path(job['checkpoint']).parent
        if core.digest(folder/'predictions.csv')!=job['predictions_sha256'] or core.digest(folder/'result.json')!=job['result_sha256']:
            raise ValueError('Fold evidence changed')
        expected={r['id']:r['predicted_label'] for r in core.read_csv(folder/'predictions.csv')}
        sample=select([r for r in rows if assignments[r['group']]==job['fold']],512,17)
        inverse={i:v for v,i in classes.items()}; predictions=[]
        with torch.inference_mode():
            for x,_ in DataLoader(cache.dataset(sample,classes),batch_size=128,num_workers=0):
                predictions.extend(inverse[i] for i in model(x.to(device))[0].argmax(1).cpu().tolist())
        disagreements=sum(p!=expected[r['id']] for p,r in zip(predictions,sample))
        if len(predictions)!=len(sample) or disagreements>max(1,len(sample)*.002): raise ValueError(f'Fold replay mismatch: {job["fold"]}')
        results.append({'fold':job['fold'],'sample_rows':len(sample),'disagreements':disagreements})
    return results


def shuffle_by_document(rows,matrix,seed):
    groups={}
    for i,row in enumerate(rows): groups.setdefault(row['group'],[]).append(i)
    if len(groups)<2: raise ValueError('Need multiple document groups for shuffled control')
    keys=sorted(groups); rng=np.random.default_rng(seed); permutation=rng.permutation(keys); result=np.empty_like(matrix)
    for i,key in enumerate(permutation):
        indexes=groups[key]; donor=groups[permutation[(i+1)%len(permutation)]]
        if not np.allclose(matrix[indexes],matrix[indexes[0]]) or not np.allclose(matrix[donor],matrix[donor[0]]): raise ValueError('Context is not constant within a document')
        result[indexes]=matrix[donor[0]]
    return result


def geometry(root,manifest,rows,assignments,plan,cache_path,context_path,output,device):
    cache=ImageCache(cache_path,rows,96,core.digest(manifest)); job=plan['jobs'][0]
    replays=replay_folds(cache,rows,assignments,plan,device)
    write_csv(output/'fold-replay.csv',replays)
    model,classes=model_for(job,rows,assignments,device)
    reference=select([r for r in rows if assignments[r['group']]!=1],10000,17); query=select([r for r in rows if assignments[r['group']]==1],2000,42)
    context=load_context(context_path,rows)
    raw=[]; learned=[]
    with torch.inference_mode():
        for x,_ in DataLoader(cache.dataset(reference+query,classes),batch_size=128,num_workers=0):
            x=x.to(device); raw.append(F.adaptive_avg_pool2d(1-x,(16,16)).flatten(1).cpu().numpy()); learned.append(model(x)[1].cpu().numpy())
    matrices={'raw_ink_16x16':normalize(np.concatenate(raw)), 'weighted_cnn':normalize(np.concatenate(learned))}
    metadata,fields=metadata_vectors(reference,query,context)
    context_control='no_varying_context'
    if metadata is not None:
        matrices['context_only']=metadata; matrices['visual_context_equal']=np.concatenate((matrices['weighted_cnn'],metadata),axis=1)/np.sqrt(2)
        try:
            shuffled=np.concatenate((shuffle_by_document(reference,metadata[:len(reference)],17),shuffle_by_document(query,metadata[len(reference):],18)))
        except ValueError as exc:
            context_control='skipped: '+str(exc)
        else:
            matrices['visual_context_shuffled']=np.concatenate((matrices['weighted_cnn'],shuffled),axis=1)/np.sqrt(2)
            context_control='completed'
    results=[]; summary=[]
    for name,matrix in matrices.items():
        ranks=retrieval(matrix,reference,query,name); results.extend(ranks); r=np.array([v['rank'] for v in ranks]); group_names=sorted({v['group'] for v in ranks}); macro=float(np.mean([np.mean([v['rank']==1 for v in ranks if v['group']==g]) for g in group_names])); summary.append({'representation':name,'queries':len(r),'reference_images':len(reference),'supported':int((r>0).sum()),'top1':float((r==1).mean()),'top5':float(((r>0)&(r<=5)).mean()),'mrr':float(np.mean(np.where(r>0,1/np.maximum(r,1),0))),'macro_group_top1':macro})
    write_csv(output/'ranks.csv',results); write_csv(output/'comparison.csv',summary)
    write_csv(output/'sample.csv',[{'id':r['id'],'partition':'reference' if i<len(reference) else 'validation','label':r['label'],'group':r['group'],'sha256':r['sha256']} for i,r in enumerate(reference+query)])
    np.savez_compressed(output/'vectors.npz',**matrices)
    with (output/'visual-observations.jsonl').open('x',encoding='utf-8') as f:
        for i,r in enumerate(reference+query):
            f.write(json.dumps({'id':r['id'],'partition':'reference' if i<len(reference) else 'validation','group':r['group'],'label':r['label'],'image_sha256':r['sha256'],'source_url':r.get('source_url'),'source_archive':r.get('source_archive'),'source_member':r.get('source_member'),'context':context.get(r['id'],{})},allow_nan=False)+'\n')
    return {'results':summary,'fold_replay':replays,'context_fields':fields,'context_control_status':context_control,'context_sha256':core.digest(context_path),'cache_pixels_sha256':cache.metadata['pixels_sha256'],'limitations':['Fold 1 only; sampled gallery, not full-gallery retrieval.','Context is categorical source-reviewed metadata, not linguistic sequence or independent historical truth.','Equal-weight visual/context late fusion; document-shuffled control; no cross-corpus visual-text pairing.']}


def holdout(root,manifest,rows,assignments,plan,output,device):
    all_rows=core.read_csv(manifest); test=[r for r in all_rows if r['partition']=='test']; image_root=root/'releases/hiragana-v1-candidate'
    if not test or {r['group'] for r in test}&{r['group'] for r in rows}: raise ValueError('Invalid test grouping')
    classes={v:i for i,v in enumerate(sorted({r['label'] for r in rows}))}; inverse={i:v for v,i in classes.items()}
    models=[model_for(j,rows,assignments,device) for j in plan['jobs']]
    for r in test:
        if core.digest(image_path(image_root,r['image_path']))!=r['sha256']: raise ValueError(f'Test checksum mismatch: {r["id"]}')
    details=[]; n=0
    with torch.inference_mode():
        for x,y in DataLoader(GlyphDataset(test,image_root,classes,96,'rgb'),batch_size=128,num_workers=0):
            x=x.to(device); scores=torch.zeros((len(x),len(classes)),device=device)
            for model,local in models:
                indexes=[classes[label] for label,_ in sorted(local.items(),key=lambda v:v[1])]
                scores[:,indexes]+=model(x)[0].softmax(1)/len(models)
            order=scores.argsort(dim=1,descending=True,stable=True).cpu().numpy()
            for i,target in enumerate(y.tolist()):
                row=test[n+i]; rank=int(np.flatnonzero(order[i]==target)[0]+1) if target>=0 else 0
                details.append({'id':row['id'],'group':row['group'],'label':row['label'],'predicted':inverse[int(order[i,0])],'rank':rank})
            n+=len(x)
    if n!=len(test): raise ValueError('Incomplete test coverage')
    write_csv(output/'predictions.csv',details); r=np.array([v['rank'] for v in details]); support=Counter(v['label'] for v in details); correct=Counter(v['label'] for v in details if v['rank']==1)
    return {'queries':n,'supported':int((r>0).sum()),'accuracy':float((r==1).mean()),'balanced_accuracy':float(np.mean([correct[l]/v for l,v in support.items()])),'macro_f1':float(f1_score([v['label'] for v in details],[v['predicted'] for v in details],labels=sorted(support),average='macro',zero_division=0)),'top5':float(((r>0)&(r<=5)).mean()),'mrr':float(np.mean(np.where(r>0,1/np.maximum(r,1),0))),'limitations':['Fixed ensemble of five development-fold classifiers. Internal manuscript-disjoint holdout, not external benchmark. No post-test selection.']}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=('freeze','geometry','holdout'))
    for name in ('root','fold-plan','output'): p.add_argument('--'+name,type=Path,required=True)
    for name in ('cv','plan','cache','context','replay'): p.add_argument('--'+name,type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu'); p.add_argument('--confirm-holdout',action='store_true'); a=p.parse_args()
    if a.action=='freeze':
        if not a.cv: p.error('--cv required')
        print(json.dumps(freeze(a.root,a.fold_plan,a.cv,a.output),indent=2)); return
    if not a.plan or (a.action=='geometry' and (not a.cache or not a.context)) or (a.action=='holdout' and (not a.confirm_holdout or not a.replay)): p.error('Missing plan, geometry inputs or explicit holdout confirmation')
    manifest,rows,assignments,evidence=inventory(a.root,a.fold_plan); plan=read_json(a.plan); plan_sha=core.digest(a.plan)
    if plan['manifest_sha256']!=core.digest(manifest) or plan['folds_sha256']!=evidence['folds_sha256'] or plan['implementation_sha256']!=core.digest(Path(__file__)) or plan['model_sha256']!=core.digest(Path(visual.__file__)) or [j['fold'] for j in plan['jobs']]!=list(range(1,6)) or plan['test_evaluated'] is not False: raise ValueError('Frozen plan mismatch')
    if a.action=='holdout':
        replay=read_json(a.replay/'summary.json')
        if replay['test_evaluated'] is not False or replay['plan_sha256']!=plan_sha or [r['fold'] for r in replay['fold_replay']]!=list(range(1,6)) or core.digest(a.replay/'fold-replay.csv')!=replay['output_sha256']['fold-replay.csv']:
            raise ValueError('Completed matching visual replay required')
    from contextlib import nullcontext
    from pictoglyphml.training.runtime.devices import discover,select_devices,exclusive_session
    lock=exclusive_session(a.root,Path.cwd(),select_devices(['0'],discover()),legacy_aliases=(Path('/mnt/i/PictoGlyph/research/experiments/eligible-embeddings.lock'),)) if a.device=='cuda' else nullcontext()
    torch.set_num_threads(2)
    with lock:
        if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        a.output.mkdir(parents=True,exist_ok=False)
        result=geometry(a.root,manifest,rows,assignments,plan,a.cache,a.context,a.output,a.device) if a.action=='geometry' else holdout(a.root,manifest,rows,assignments,plan,a.output,a.device)
        if core.digest(a.plan)!=plan_sha or core.digest(manifest)!=plan['manifest_sha256'] or any(core.digest(Path(j['checkpoint']))!=j['checkpoint_sha256'] for j in plan['jobs']): raise ValueError('Evidence changed')
        report={**result,'plan_sha256':plan_sha,'manifest_sha256':plan['manifest_sha256'],'test_evaluated':a.action=='holdout','output_sha256':{p.name:core.digest(p) for p in a.output.iterdir() if p.is_file()}}
        write_json(a.output/'summary.json',report); print(json.dumps(report,indent=2))


if __name__=='__main__': main()
