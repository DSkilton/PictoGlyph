from __future__ import annotations

import argparse
import fcntl
import json
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from pictoglyphml.evaluation.extension.core import SEED, digest, manifest, output_directory, read_csv, write_csv, write_json

FOLDS = 5
EPOCHS = 10
SIZE = 96
EMBEDDING = 128
BATCH = 32
LEARNING_RATE = .001
MODES = ('cnn','weighted','hybrid')


def plan(rows, folds=FOLDS, seed=SEED):
    if any(r['partition'] not in ('train','validation') for r in rows):
        raise ValueError('Reserved data forbidden')
    groups = np.array([r['group'] for r in rows])
    labels = np.array([r['label'] for r in rows])
    split = StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=seed)
    assignments, summary = {}, []
    for fold,(tr,va) in enumerate(split.split(np.zeros(len(rows)),labels,groups),1):
        if set(groups[tr]) & set(groups[va]) or not len(tr) or not len(va):
            raise ValueError('Invalid group split')
        for group in set(groups[va]):
            if group in assignments:
                raise ValueError('Group assigned twice')
            assignments[group]=fold
        missing=set(labels[va])-set(labels[tr])
        summary.append({'fold':fold,'train_images':len(tr),'validation_images':len(va),'train_groups':len(set(groups[tr])),'validation_groups':len(set(groups[va])),'train_classes':len(set(labels[tr])),'validation_classes':len(set(labels[va])),'unsupported_queries':sum(v in missing for v in labels[va]),'unsupported_labels':';'.join(sorted(missing))})
    if set(assignments)!=set(groups):
        raise ValueError('Incomplete group allocation')
    return assignments,summary


def make_plan(root,output,folds):
    path,rows=manifest(root)
    assignments,summary=plan(rows,folds)
    output_directory(output)
    write_csv(output/'folds.csv',[{'group':g,'fold':f} for g,f in sorted(assignments.items())])
    write_csv(output/'coverage.csv',summary)
    write_json(output/'plan.json',{'manifest_sha256':digest(path),'folds_sha256':digest(output/'folds.csv'),'fold_count':folds,'seed':SEED,'test_evaluated':False,'protocol':'Approximate stratification by label with complete manuscript groups. All original development images eligible; original reserved test excluded.'})
    for row in summary:
        print(row,flush=True)
    print(f'Fold plan: {output}',flush=True)


@contextmanager
def gpu_lock(root):
    from pictoglyphml.training.queue.configuration import QueueConfiguration
    config=QueueConfiguration(root=root,repository=Path.cwd(),additional_locks=(Path('/mnt/i/PictoGlyph/research/experiments/eligible-embeddings.lock'),))
    with ExitStack() as stack:
        locks = (config.directory / 'extended-runner.lock', *config.gpu_locks)
        for path in locks:
            if not path.parent.is_dir():
                if path == Path.home()/'.local/state/pictoglyph/gpu0.lock':
                    path.parent.mkdir(parents=True,exist_ok=True)
                else:
                    raise ValueError(f'GPU lock directory missing: {path.parent}')
            stream=stack.enter_context(path.open('a'))
            try:
                fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('GPU queue owns a required lock; CV not started') from exc
        yield


def train_fold(train,validation,image_root,mode,epochs,device,threads,folder,seed=SEED,hybrid_config=None):
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from pictoglyphml.training.visual_research.data import GlyphDataset
    from pictoglyphml.models.visual import GlyphCNN
    from pictoglyphml.models.specialist import ModelConfig, SpecialistModel
    if {r['group'] for r in train}&{r['group'] for r in validation} or any(r['partition']=='test' for r in train+validation):
        raise ValueError('Fold leakage')
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    if device.startswith('cuda'):
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False
    classes={v:i for i,v in enumerate(sorted({r['label'] for r in train}))}
    architecture = dict(hybrid_config or {'architecture':'hybrid','size':SIZE,'width':128,'depth':2,'heads':4,'embedding':EMBEDDING}, classes=len(classes))
    size = architecture['size'] if mode == 'hybrid' else SIZE
    model=SpecialistModel(ModelConfig(**architecture)) if mode=='hybrid' else GlyphCNN(len(classes),EMBEDDING)
    model=model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE)
    frequency=Counter(r['label'] for r in train)
    counts=torch.tensor([frequency[label] for label in classes],dtype=torch.float32)
    weights=counts.rsqrt()
    weights=(weights/((weights*counts).sum()/counts.sum())).to(device)
    tr=GlyphDataset(train,image_root,classes,size,'rgb')
    va=GlyphDataset(validation,image_root,classes,size,'rgb')
    history=[]
    for epoch in range(1,epochs+1):
        loader=DataLoader(tr,batch_size=BATCH,shuffle=True,generator=torch.Generator().manual_seed(seed+epoch-1))
        model.train()
        loss_sum,seen=0.,0
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(x)[0]
            ce=F.cross_entropy(logits,y,reduction='none')
            loss=(ce*weights[y]).mean() if mode=='weighted' else ce.mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward();optimizer.step()
            loss_sum+=float(loss.detach())*len(y);seen+=len(y)
        history.append({'epoch':epoch,'training_loss':loss_sum/seen})
        print(f'{folder.name}: epoch {epoch}/{epochs}, training loss {loss_sum/seen:.6f}',flush=True)
    model.eval()
    predictions=[]
    inverse={i:v for v,i in classes.items()}
    with torch.inference_mode():
        for x,_ in DataLoader(va,batch_size=BATCH):
            predictions.extend(inverse[v] for v in model(x.to(device))[0].argmax(1).cpu().tolist())
    details=[{'id':r['id'],'label':r['label'],'group':r['group'],'predicted_label':p,'supported':r['label'] in classes,'correct':p==r['label']} for r,p in zip(validation,predictions)]
    from sklearn.metrics import f1_score
    observed=sorted({r['label'] for r in validation})
    correct=Counter(r['label'] for r in details if r['correct'])
    support=Counter(r['label'] for r in validation)
    summary={'accuracy':sum(r['correct'] for r in details)/len(details),'balanced_accuracy':float(np.mean([correct[l]/support[l] for l in observed])),'macro_f1':float(f1_score([r['label'] for r in details],predictions,labels=observed,average='macro',zero_division=0)),'queries':len(details),'unsupported':sum(not r['supported'] for r in details)}
    output_directory(folder)
    torch.save({'model':model.state_dict(),'classes':classes,'mode':mode,'epochs':epochs,'size':size,'embedding':architecture['embedding'] if mode=='hybrid' else EMBEDDING,'model_config':architecture if mode=='hybrid' else None},folder/'final.pt')
    write_csv(folder/'history.csv',history)
    write_csv(folder/'predictions.csv',details)
    write_json(folder/'result.json',{**summary,'checkpoint_sha256':digest(folder/'final.pt'),'test_evaluated':False})
    return summary


def run(args):
    from pictoglyphml.training.visual_research.data import image_path
    path,rows=manifest(args.root)
    plan_file=args.plan/'folds.csv'
    evidence=json.loads((args.plan/'plan.json').read_text())
    if evidence['manifest_sha256']!=digest(path) or evidence['folds_sha256']!=digest(plan_file):
        raise ValueError('Fold plan changed')
    assignments,summary=plan(rows,evidence['fold_count'])
    if assignments!={r['group']:int(r['fold']) for r in read_csv(plan_file)}:
        raise ValueError('Plan differs from deterministic allocation')
    hybrid_config=None
    if 'hybrid' in args.models:
        from pictoglyphml.training.context_research.analysis import completed_run, snapshot, SUCCESS
        from pictoglyphml.training.queue.configuration import QueueConfiguration
        config=QueueConfiguration(root=args.root,repository=Path.cwd())
        job=next(j for j in snapshot(config) if j['id']=='hiragana-hybrid')
        if job['status'] not in SUCCESS:
            raise ValueError('Verified hybrid configuration required')
        item=completed_run(config,job)
        if item['summary']['release_sha256'] != digest(path):
            raise ValueError('Hybrid release mismatch')
        hybrid_config=item['settings']['model']
    from contextlib import nullcontext
    lock=gpu_lock(args.root) if args.device.startswith('cuda') else nullcontext()
    with lock:
        image_root=args.root/'releases'/'hiragana-v1-candidate'
        for r in rows:
            if digest(image_path(image_root,r['image_path']))!=r['sha256']:
                raise ValueError(f'Image checksum mismatch: {r["id"]}')
        output_directory(args.output)
        write_json(args.output/'configuration.json',{'manifest_sha256':digest(path),'plan_sha256':digest(plan_file),'models':args.models,'epochs':args.epochs,'seed':SEED,'device':args.device,'test_evaluated':False,'hybrid_config':hybrid_config,'source_hashes':{str(p):digest(p) for p in [Path(__file__),Path(__file__).with_name('core.py'),Path.cwd()/'pictoglyphml/training/visual_research/data.py',Path.cwd()/'pictoglyphml/models/visual.py',Path.cwd()/'pictoglyphml/models/specialist.py',Path.cwd()/'pictoglyphml/configuration/learning.py']},'selection':'Fixed final epoch; no fold validation used for training, checkpoint selection or LR schedule. Fresh random initialisation. Hybrid reuses architecture settings only; fixed shared optimiser protocol differs from earlier training.'})
        results=[]
        for fold in range(1,evidence['fold_count']+1):
            train=[r for r in rows if assignments[r['group']]!=fold]
            val=[r for r in rows if assignments[r['group']]==fold]
            for mode in args.models:
                result=train_fold(train,val,image_root,mode,args.epochs,args.device,args.threads,args.output/f'fold-{fold}-{mode}',hybrid_config=hybrid_config)
                results.append({'fold':fold,'model':mode,**result})
                print(results[-1],flush=True)
        write_csv(args.output/'fold-results.csv',results)
        aggregate=[]
        for mode in args.models:
            subset=[r for r in results if r['model']==mode]
            for metric in ('accuracy','balanced_accuracy','macro_f1'):
                values=[r[metric] for r in subset]
                aggregate.append({'model':mode,'metric':metric,'mean':float(np.mean(values)),'sample_std':float(np.std(values,ddof=1)),'worst':min(values)})
        write_csv(args.output/'summary.csv',aggregate)
        print(f'Cross-validation complete: {args.output}',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('plan','train'))
    for name in ('root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--folds',type=int,default=FOLDS)
    p.add_argument('--plan',type=Path)
    p.add_argument('--models',nargs='+',choices=MODES,default=['cnn'])
    p.add_argument('--epochs',type=int,default=EPOCHS)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    p.add_argument('--confirm-fresh-training',action='store_true')
    a=p.parse_args()
    if a.action=='plan':
        make_plan(a.root,a.output,a.folds)
    elif not a.plan or not a.confirm_fresh_training or a.epochs<1 or a.threads<1 or len(set(a.models))!=len(a.models):
        p.error('Training requires a fold plan, explicit confirmation, positive epochs/threads and distinct models')
    else:
        run(a)


if __name__=='__main__':
    main()
