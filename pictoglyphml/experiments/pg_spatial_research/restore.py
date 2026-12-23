from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from ..pg_extended_research.common import json_write, safe_image, sha, verify
from .models import ConvRestorer, GridRestorer, composite


class Glyphs(Dataset):
    def __init__(self,rows,root,size):
        self.rows=rows;self.root=root;self.size=size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        with Image.open(safe_image(self.root,row,check=False)) as image:
            if image.width*image.height>60_000_000:
                raise ValueError('Image pixel limit exceeded')
            rgba=ImageOps.exif_transpose(image).convert('RGBA')
            white=Image.new('RGBA',rgba.size,'white');white.alpha_composite(rgba)
            grey=ImageOps.contain(white.convert('L'),(self.size,self.size),Image.Resampling.LANCZOS)
            canvas=Image.new('L',(self.size,self.size),255)
            canvas.paste(grey,((self.size-grey.width)//2,(self.size-grey.height)//2))
            ink=1-np.asarray(canvas,dtype=np.float32)/255.
        return torch.from_numpy(ink.copy())[None],index


def damaged(target,ids,seed,ratio):
    n,_,h,w=target.shape
    mask=torch.zeros_like(target)
    side=max(1,min(h-1,w-1,round(math.sqrt(ratio)*min(h,w))))
    for i,index in enumerate(ids.tolist()):
        rng=np.random.default_rng(np.random.SeedSequence([seed,index]))
        y=int(rng.integers(0,h-side+1));x=int(rng.integers(0,w-side+1))
        mask[i,:,y:y+side,x:x+side]=1
    return target*(1-mask),mask


def load_batches(ds,batch,workers,seed,shuffle):
    return DataLoader(ds,batch_size=batch,num_workers=workers,shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed),pin_memory=False)


def metric_totals(pred,target,mask):
    p=(pred>=.5)&(mask>0);t=(target>=.5)&(mask>0)
    return np.array([float(((pred-target).abs()*mask).sum()),float(((pred-target).square()*mask).sum()),
                     int(mask.sum()),int((p&t).sum()),int((p|t).sum()),int(t.sum()),int(p.sum())],dtype=np.float64)


def metric_result(t):
    mae,mse,n,intersection,union,truth,pred=t
    return {'masked_mae':mae/n,'masked_mse':mse/n,'masked_ink_iou':intersection/union if union else None,
            'masked_ink_recall':intersection/truth if truth else None,'masked_ink_precision':intersection/pred if pred else None,
            'masked_pixels':int(n),'target_ink_pixels':int(truth)}


def evaluate(model,ds,args,ratio,steps,visual=None):
    model.eval();totals=np.zeros(7);blank=np.zeros(7);examples=[]
    rng=torch.Generator(device=args.device).manual_seed(91723)
    with torch.inference_mode():
        for target,ids in load_batches(ds,args.batch_size,args.workers,2026,False):
            target=target.to(args.device);observed,mask=damaged(target,ids,8021,ratio)
            logits=model(observed,mask,steps=steps,generator=rng)
            pred=composite(logits,observed,mask)
            totals+=metric_totals(pred,target,mask);blank+=metric_totals(observed,target,mask)
            if visual is not None and len(examples)<12:
                for i in range(min(12-len(examples),len(target))):
                    examples.append(torch.cat((target[i],observed[i],mask[i],pred[i]),dim=2).cpu().numpy()[0])
    if visual is not None and examples:
        sheet=np.concatenate(examples,axis=0)
        Image.fromarray(np.uint8(np.clip(1-sheet,0,1)*255)).save(visual)
    return {'model':metric_result(totals),'blank_fill':metric_result(blank)}


def atomic_save(value,path):
    temp=path.with_suffix('.tmp')
    torch.save(value,temp);temp.replace(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--job',required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    payload=json.loads(args.plan.read_text())
    job=next(j for j in payload['jobs'] if j['name']==args.job)
    settings=payload['settings']
    for k,v in settings.items():
        setattr(args,k,v)
    if payload['code']!=code_identity():
        raise ValueError('Plan code changed')
    verify(args.manifest,args.release_sha256)
    coh=args.plan.parent/'cohort.json'
    verify(coh,payload['cohort_sha256'])
    rows=json.loads(coh.read_text())
    out=args.plan.parent/job['name']
    if args.resume:
        if json.loads((out/'status.json').read_text())['status']!='PAUSED':
            raise ValueError('Only cooperatively paused jobs can resume')
    else:
        out.mkdir()
    try:
        torch.set_num_threads(args.cpu_threads)
        torch.manual_seed(job['seed'])
        if args.device.startswith('cuda'):
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA not available')
            torch.cuda.manual_seed_all(job['seed'])
            torch.backends.cudnn.benchmark=False
            torch.backends.cudnn.deterministic=True
        for i,row in enumerate(rows['train']+rows['validation'],1):
            safe_image(args.image_root,row,check=True)
            if i%5000==0:
                print(f'Verified {i:,} images',flush=True)
        tr=Glyphs(rows['train'],args.image_root,args.size);va=Glyphs(rows['validation'],args.image_root,args.size)
        model=(ConvRestorer() if job['model']=='cnn' else GridRestorer(stochastic=job['model']=='nca')).to(args.device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        history=[];best=float('inf');best_state=None;bad=0
        identity=hashlib.sha256((sha(args.plan)+job['name']+str(torch.__version__)+torch.device(args.device).type).encode()).hexdigest()
        if args.resume:
            checkpoint=torch.load(out/'latest.pt',map_location='cpu',weights_only=True)
            if checkpoint['identity']!=identity:
                raise ValueError('Resume identity changed')
            model.load_state_dict(checkpoint['model']);opt.load_state_dict(checkpoint['optimiser'])
            history=checkpoint['history'];best=checkpoint['best'];best_state=checkpoint['best_state'];bad=checkpoint['bad']
        json_write(out/'status.json',{'status':'RUNNING','reserved_test_evaluated':False})
        for epoch in range(len(history),args.epochs):
            if bad>=args.patience:
                break
            model.train();total=0.;count=0
            rng=torch.Generator(device=args.device).manual_seed(job['seed']+epoch*313)
            start=time.monotonic()
            for target,ids in load_batches(tr,args.batch_size,args.workers,job['seed']+epoch,True):
                target=target.to(args.device)
                observed,mask=damaged(target,ids,17000+epoch,.4)
                opt.zero_grad(set_to_none=True)
                logits=model(observed,mask,steps=job['steps'],generator=rng)
                loss=(F.binary_cross_entropy_with_logits(logits,target,reduction='none',pos_weight=target.new_tensor(3.))*mask).sum()/mask.sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
                total+=float(loss.detach())*len(target);count+=len(target)
            metrics=evaluate(model,va,args,.4,job['steps'])
            value=metrics['model']['masked_mae']
            if value<best:
                best=value;bad=0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                bad+=1
            history.append({'epoch':epoch+1,'loss':total/count,'validation':metrics,'seconds':time.monotonic()-start})
            atomic_save({'identity':identity,'model':model.state_dict(),'optimiser':opt.state_dict(),'history':history,
                         'best':best,'best_state':best_state,'bad':bad},out/'latest.pt')
            json_write(out/'history.json',history);print(history[-1],flush=True)
            if (args.plan.parent/'PAUSE').exists():
                json_write(out/'status.json',{'status':'PAUSED','epoch':epoch+1,'reserved_test_evaluated':False})
                return
        model.load_state_dict(best_state)
        atomic_save(best_state,out/'best.pt')
        scores={}
        for ratio in (.25,.4,.6):
            stepset=[1] if job['model']=='cnn' else sorted({4,job['steps'],16})
            for steps in stepset:
                scores[f'{ratio:g}/steps{steps}']=evaluate(model,va,args,ratio,steps,
                        out/'examples.png' if ratio==.4 and steps==job['steps'] else None)
        json_write(out/'summary.json',{'status':'COMPLETED_DEVELOPMENT','job':job,'parameters':sum(p.numel() for p in model.parameters()),
                  'train':len(tr),'validation':len(va),'epochs':len(history),'best_epoch':min(history,key=lambda row:row['validation']['model']['masked_mae'])['epoch'],
                  'cohort_sha256':payload['cohort_sha256'],'metrics':scores,'reserved_test_evaluated':False,
                  'note':'Synthetic square masks on known glyphs; no claim of historical restoration.'})
        json_write(out/'status.json',{'status':'COMPLETED','reserved_test_evaluated':False})
    except BaseException as exc:
        json_write(out/'status.json',{'status':'FAILED','error':str(exc),'reserved_test_evaluated':False})
        raise


def code_identity():
    return {p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


if __name__=='__main__':
    main()
