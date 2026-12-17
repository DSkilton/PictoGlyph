"""Freeze a validation-only selection, then evaluate once on the separately approved test partition."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from .observation_downstream import metadata, unit, supports, metrics
from .observation_learning import ModalityFusionEncoder
from .research_story import sha, dump, read, verify_bundle


def select(split, runs, output):
    split=Path(split);verify_bundle(split); choices=[]
    for folder in map(Path,runs):
        report=read(folder/'summary.json')
        if report['status']!='DEVELOPMENT_VALIDATION_ONLY' or report['snapshot_sha256']!=sha(split/'development.json') or report['cohort_sha256']!=sha(split/'development.csv'):raise ValueError('Development inputs differ')
        arms={r['arm'] for r in report['runs']}
        for arm in arms-{'shuffled_context','keras_fusion'}:
            selected=[r for r in report['runs'] if r['arm']==arm]; seeds=[r['seed'] for r in selected]
            if len(set(seeds))!=len(seeds):raise ValueError('Duplicate seeds')
            k=max(map(int,selected[0]['metrics'])); paired=[]; files={}
            for r in selected:
                tag=f"{arm}-{r['seed']}"; pair=r.get('pooled_gallery_metrics') or r['metrics']; paired.append(pair[str(k)]['mrr'])
                for name in (f'{tag}.pt',f'{tag}.npz'):files[name]=sha(folder/name)
            choices.append({'run':str(folder.resolve()),'arm':arm,'optimizer':report.get('optimizer','adamw'),'learning_rate':report.get('learning_rate'),'seeds':seeds,'support':k,'mrr':float(np.mean(paired)),'files':files,'summary_sha256':sha(folder/'summary.json')})
    if not choices:raise ValueError('No supported PyTorch candidates')
    if len({(tuple(sorted(c['seeds'])),c['support']) for c in choices})!=1:raise ValueError('Compare identical seeds and support protocol')
    winner=max(choices,key=lambda c:(c['mrr'],c['arm'],c['run'])); output=Path(output)
    if output.exists():raise FileExistsError(output)
    dump(output,{'status':'VALIDATION_SELECTION_FROZEN','split_sha256':sha(split/'summary.json'),'selection_rule':'highest mean validation MRR at largest predeclared support; pooled gallery if approved augmentation; shuffled context excluded','candidates':choices,'winner':winner})
    return winner


def evaluate_test(split, selection, approval, out, device='cuda:0'):
    split=Path(split); verify_bundle(split); pick=read(selection); approved=read(approval)
    if pick['status']!='VALIDATION_SELECTION_FROZEN' or pick['split_sha256']!=sha(split/'summary.json'):raise ValueError('Selection not linked to split')
    if approved.get('test_approved') is not True or approved.get('selection_sha256')!=sha(selection) or approved.get('test_sha256')!=sha(split/'test.json') or not all(str(approved.get(k,'')).strip() for k in ('reviewer','evidence')):raise ValueError('Explicit independent test approval required')
    if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    winner=pick['winner'];root=Path(winner['run'])
    if sha(root/'summary.json')!=winner['summary_sha256'] or any(sha(root/k)!=v for k,v in winner['files'].items()):raise ValueError('Selected model changed')
    def cohort(name):
        with (split/f'{name}.csv').open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
    dev=sorted([r for r in cohort('development') if r['partition']=='reference'],key=lambda r:r['observation_id']);test=sorted(cohort('test'),key=lambda r:r['observation_id']);dev_snapshot=read(split/'development.json');test_snapshot=read(split/'test.json'); refs={str(r['id']):r for r in dev_snapshot['records']};tests={str(r['id']):r for r in test_snapshot['records']};n=len(dev); labels=np.array([r['label'] for r in dev+test]); groups=np.array([r['group'] for r in dev+test]);classes=sorted(set(labels[:n]));records=[tests[r['observation_id']] for r in test];x=unit([r['vector'] for r in records]); ref=unit([refs[r['observation_id']]['vector'] for r in dev]);out=Path(out);out.mkdir(parents=True,exist_ok=False); results=[]
    for seed in winner['seeds']:
        tag=f"{winner['arm']}-{seed}";state=torch.load(root/f'{tag}.pt',map_location='cpu',weights_only=True)
        if state['classes']!=classes or state['profile_key']!=test_snapshot['profile_key']:raise ValueError('Model class/profile mismatch')
        vocab=state['vocabulary'];m=np.asarray([[metadata(r).get(f)==v for f,v in vocab] for r in records],dtype=np.float32); model=ModalityFusionEncoder(state['image_dimension'],state['metadata_dimension'],0,len(classes),state['mode'],state['dimension']).to(device);model.load_state_dict(state['model']);model.eval();zz=[]
        with torch.no_grad():
            for i in range(0,len(x),128):
                X=torch.tensor(x[i:i+128],device=device); M=torch.tensor(m[i:i+128],device=device);p=M.ne(0).any(1);zz.append(model(X,M,X.new_zeros((len(X),0)),p,torch.zeros_like(p))['combined'].cpu().numpy())
        z=unit(np.concatenate(zz));
        with np.load(root/f'{tag}.npz',allow_pickle=False) as data:
            ids=data['observation_ids'].astype(str);idx={v:i for i,v in enumerate(ids)};gallery=unit(data['gallery_embedding'][[idx[r['observation_id']] for r in dev]])
        selected=supports(labels,groups,n,classes,seed);k=winner['support'];p=unit([gallery[s[:k]].mean(0) for s in selected]);raw=unit([ref[s[:k]].mean(0) for s in selected]);results.append({'seed':seed,'learned':metrics(z@p.T,labels[n:],classes),'raw':metrics(x@raw.T,labels[n:],classes)})
        # Store row-level errors for qualitative inspection.
        order=np.argsort(-(z@p.T),axis=1,kind='stable');top=np.asarray(classes)[order[:,:min(5,len(classes))]];pred=top[:,0];
        with (out/f'{tag}-predictions.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['observation_id','label','prediction','top5']);w.writerows((r['observation_id'],r['label'],p,'|'.join(t)) for r,p,t in zip(test,pred,top))
        np.savez_compressed(out/f'{tag}.npz',observation_ids=np.array([r['observation_id'] for r in test]),embedding=z,labels=labels[n:],partition=np.array(['test']*len(test)))
    report={'status':'INDEPENDENT_TEST_EVALUATION','selection_sha256':sha(selection),'cohort_sha256':sha(split/'test.csv'),'test_sha256':sha(split/'test.json'),'winner':winner,'results':results};dump(out/'summary.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True);s=sub.add_parser('select');s.add_argument('--split',type=Path,required=True);s.add_argument('--runs',type=Path,nargs='+',required=True);s.add_argument('--output',type=Path,required=True);t=sub.add_parser('test');t.add_argument('--split',type=Path,required=True);t.add_argument('--selection',type=Path,required=True);t.add_argument('--approval',type=Path,required=True);t.add_argument('--output',type=Path,required=True);t.add_argument('--device',default='cuda:0');a=p.parse_args();print(json.dumps(select(a.split,a.runs,a.output) if a.action=='select' else evaluate_test(a.split,a.selection,a.approval,a.output,a.device),indent=2))
if __name__=='__main__':main()
