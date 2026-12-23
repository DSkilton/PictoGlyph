from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import f1_score,balanced_accuracy_score

from .baseline import GlyphCNN
from .checkpoint import EpochCheckpoint
from .common import safe_image, sha, json_write, csv_write, sampled

OPTIMISERS=('adamw','adam','sgd','momentum','nag','rmsprop')


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True


def optimiser(model,name,lr,weight_decay,momentum=.9):
    params=model.parameters()
    if name=='adamw':
        return torch.optim.AdamW(params,lr=lr,weight_decay=weight_decay)
    if name=='adam':
        return torch.optim.Adam(params,lr=lr,weight_decay=weight_decay)
    if name in ('sgd','momentum','nag'):
        return torch.optim.SGD(params,lr=lr,weight_decay=weight_decay,momentum=0.0 if name=='sgd' else momentum,nesterov=name=='nag')
    if name=='rmsprop':
        return torch.optim.RMSprop(params,lr=lr,weight_decay=weight_decay)
    raise ValueError(name)


class Images(Dataset):
    def __init__(self,rows,root,classes,size):
        self.rows=rows;self.root=root;self.classes=classes;self.size=size
    def __len__(self):
        return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        p=safe_image(self.root,r,check=False)
        with Image.open(p) as source:
            if source.width*source.height>60_000_000:
                raise ValueError(f'Image exceeds pixel limit: {r["id"]}')
            image=ImageOps.exif_transpose(source).convert('RGBA')
            white=Image.new('RGBA',image.size,'white');white.alpha_composite(image)
            image=ImageOps.contain(white.convert('RGB'),(self.size,self.size),Image.Resampling.LANCZOS)
            canvas=Image.new('RGB',(self.size,self.size),'white')
            canvas.paste(image,((self.size-image.width)//2,(self.size-image.height)//2))
        return torch.from_numpy(np.array(canvas,dtype=np.float32).transpose(2,0,1)/255.),self.classes.get(r['label'],-1)


def loader(ds,args,seed,shuffle):
    return DataLoader(ds,batch_size=args.batch_size,shuffle=shuffle,num_workers=args.workers,generator=torch.Generator().manual_seed(seed),pin_memory=args.device.startswith('cuda'))


def mask_patches(x,ratio,patch=8):
    n,_,h,w=x.shape
    grid_h,grid_w=math.ceil(h/patch),math.ceil(w/patch)
    count=grid_h*grid_w
    take=max(1,min(count-1,round(count*ratio)))
    chosen=torch.rand((n,count),device=x.device).argsort(dim=1)[:,:take]
    coarse=torch.zeros((n,count),device=x.device,dtype=x.dtype)
    coarse.scatter_(1,chosen,1.)
    mask=F.interpolate(coarse.view(n,1,grid_h,grid_w),size=(h,w),mode='nearest')
    return x*(1-mask)+.5*mask,mask


def views(x):
    noise=torch.randn_like(x)*.04
    brightness=torch.rand((len(x),1,1,1),device=x.device)*.16+.92
    return (x*brightness+noise).clamp(0.,1.)


class Decoder(nn.Module):
    def __init__(self,dim,size):
        super().__init__()
        self.size=size
        self.net=nn.Sequential(nn.Linear(dim,128*4*4),nn.Unflatten(1,(128,4,4)),nn.ConvTranspose2d(128,64,4,2,1),nn.ReLU(),nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),nn.Conv2d(16,3,3,padding=1),nn.Sigmoid())
    def forward(self,x):
        return F.interpolate(self.net(x),size=(self.size,self.size),mode='bilinear',align_corners=False)


def contrastive_loss(a,b,temperature=.15):
    n=len(a)
    z=F.normalize(torch.cat((a,b)),dim=1)
    sim=(z @ z.T)/temperature
    sim.fill_diagonal_(float('-inf'))
    labels=(torch.arange(2*n,device=z.device)+n)%(2*n)
    return F.cross_entropy(sim,labels)


def pretrain(model,ds,args,device,output,checkpoint):
    if args.pretrain=='none':
        return []
    auxiliary=Decoder(args.embedding_dim,args.size).to(device) if args.pretrain in ('masked','denoise') else nn.Sequential(nn.Linear(args.embedding_dim,args.embedding_dim),nn.ReLU(),nn.Linear(args.embedding_dim,64)).to(device)
    opt=torch.optim.AdamW(list(model.encoder.parameters())+list(auxiliary.parameters()),lr=args.pretrain_lr,weight_decay=args.weight_decay)
    history=[]
    state=checkpoint.load('pretrain')
    if state:
        model.load_state_dict(state['model']);auxiliary.load_state_dict(state['auxiliary']);opt.load_state_dict(state['optimiser'])
        history=state['history'];checkpoint.restore_rng(state)
    for ep in range(len(history),args.pretrain_epochs):
        model.train();auxiliary.train();total=0.;count=0
        for x,_ in loader(ds,args,args.seed+ep+9000,True):
            x=x.to(device,non_blocking=True)
            if args.pretrain=='contrastive' and len(x)<2:
                continue
            opt.zero_grad(set_to_none=True)
            if args.pretrain=='masked':
                masked,mask=mask_patches(x,args.mask_ratio)
                pred=auxiliary(model.encoder(masked))
                loss=((pred-x)**2*mask).sum()/(mask.sum()*x.shape[1])
            elif args.pretrain=='denoise':
                pred=auxiliary(model.encoder(views(x)))
                loss=F.mse_loss(pred,x)
            else:
                loss=contrastive_loss(auxiliary(model.encoder(views(x))),auxiliary(model.encoder(views(x))))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite pretraining loss.')
            loss.backward();opt.step();total+=float(loss.detach())*len(x);count+=len(x)
        if not count:
            raise ValueError('No eligible pretraining batches.')
        entry={'epoch':ep+1,'loss':total/count,'examples':count}
        history.append(entry);json_write(output/'pretrain_history.json',history)
        print('pretraining',entry,flush=True)
        checkpoint.save('pretrain',{'model':model.state_dict(),'auxiliary':auxiliary.state_dict(),'optimiser':opt.state_dict(),'history':history})
    torch.save({'encoder':model.encoder.state_dict(),'auxiliary':auxiliary.state_dict()},output/'pretrained.pt')
    return history


class Generator(nn.Module):
    def __init__(self,classes,size,z=64):
        super().__init__()
        self.size=size;self.z=z
        self.label=nn.Embedding(classes,32)
        self.layers=nn.Sequential(nn.Linear(z+32,128*4*4),nn.Unflatten(1,(128,4,4)),nn.ConvTranspose2d(128,64,4,2,1),nn.ReLU(),nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),nn.Conv2d(16,3,3,padding=1),nn.Sigmoid())
    def forward(self,z,y):
        return F.interpolate(self.layers(torch.cat((z,self.label(y)),dim=1)),size=(self.size,self.size),mode='bilinear',align_corners=False)


class Discriminator(nn.Module):
    def __init__(self,classes):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,64,4,2,1),nn.LeakyReLU(.2),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.label=nn.Embedding(classes,32)
        self.head=nn.Linear(96,1)
    def forward(self,x,y):
        return self.head(torch.cat((self.encoder(x),self.label(y)),dim=1)).flatten()


def train_gan(ds,args,classes,device,out,checkpoint):
    seed_all(args.seed+40000)
    gen=Generator(classes,args.size).to(device);dis=Discriminator(classes).to(device)
    go=torch.optim.Adam(gen.parameters(),lr=args.gan_lr,betas=(.5,.999))
    do=torch.optim.Adam(dis.parameters(),lr=args.gan_lr,betas=(.5,.999))
    hist=[]
    state=checkpoint.load('gan')
    if state:
        gen.load_state_dict(state['generator']);dis.load_state_dict(state['discriminator'])
        go.load_state_dict(state['generator_optimiser']);do.load_state_dict(state['discriminator_optimiser'])
        hist=state['history'];checkpoint.restore_rng(state)
    for ep in range(len(hist),args.gan_epochs):
        gt=dt=0.;cnt=0
        for x,y in loader(ds,args,args.seed+ep+45000,True):
            x,y=x.to(device),y.to(device)
            n=len(x);z=torch.randn((n,gen.z),device=device)
            fake=gen(z,y)
            do.zero_grad(set_to_none=True)
            dl=F.binary_cross_entropy_with_logits(dis(x,y),torch.ones(n,device=device))+F.binary_cross_entropy_with_logits(dis(fake.detach(),y),torch.zeros(n,device=device))
            dl.backward();do.step()
            go.zero_grad(set_to_none=True)
            gl=F.binary_cross_entropy_with_logits(dis(fake,y),torch.ones(n,device=device))
            gl.backward();go.step()
            if not torch.isfinite(gl) or not torch.isfinite(dl):
                raise FloatingPointError('Nonfinite GAN objective.')
            gt+=float(gl.detach())*n;dt+=float(dl.detach())*n;cnt+=n
        hist.append({'epoch':ep+1,'generator_loss':gt/cnt,'discriminator_loss':dt/cnt})
        json_write(out/'gan_history.json',hist)
        print('GAN',hist[-1],flush=True)
        checkpoint.save('gan',{'generator':gen.state_dict(),'discriminator':dis.state_dict(),'generator_optimiser':go.state_dict(),'discriminator_optimiser':do.state_dict(),'history':hist})
    gen.eval();torch.save(gen.state_dict(),out/'synthetic_generator.pt')
    from PIL import ImageDraw
    count=min(20,classes);y=torch.arange(count,device=device)
    with torch.inference_mode():
        ex=gen(torch.randn(count,gen.z,device=device),y).cpu().numpy()
    sheet=Image.new('RGB',(5*112,math.ceil(count/5)*124),'white');draw=ImageDraw.Draw(sheet)
    for i,img in enumerate(ex):
        x,y=(i%5)*112,(i//5)*124
        sheet.paste(Image.fromarray((img.transpose(1,2,0)*255).astype('uint8')).resize((96,96)),(x,y))
        draw.text((x+2,y+99),f'SYNTHETIC {i}',fill='black')
    sheet.save(out/'synthetic_examples.png')
    return gen


def evaluation(model,ds,args,device):
    model.eval();pred=[];truth=[];total_loss=0.;supported=0;rank=[]
    with torch.inference_mode():
        for x,y in loader(ds,args,args.seed,False):
            logits,_=model(x.to(device))
            logits=logits.cpu();valid=y>=0
            if valid.any():
                total_loss+=float(F.cross_entropy(logits[valid],y[valid],reduction='sum'))
                supported+=int(valid.sum())
            ordered=logits.argsort(dim=1,descending=True,stable=True)
            matches=(ordered == y[:,None])
            r=torch.where(matches.any(dim=1),matches.to(torch.int64).argmax(dim=1)+1,0)
            rank.extend(r.tolist());pred.extend(ordered[:,0].tolist());truth.extend(y.tolist())
    if not supported:
        raise ValueError('No supported validation examples.')
    r=np.asarray(rank);truth=np.asarray(truth);pred=np.asarray(pred)
    keep=truth>=0
    return {'loss_supported':total_loss/supported,'total':len(truth),'supported':supported,'top1':float(np.mean(r==1)),'top5':float(np.mean((r>0)&(r<=5))),'top10':float(np.mean((r>0)&(r<=10))),'mrr':float(np.mean(np.divide(1.,r,out=np.zeros(len(r)),where=r>0))),'macro_f1_supported':float(f1_score(truth[keep],pred[keep],average='macro',zero_division=0)),'balanced_accuracy_supported':float(balanced_accuracy_score(truth[keep],pred[keep]))}


def save_vectors(model,rows,ds,args,device,out):
    out.mkdir()
    arr=np.lib.format.open_memmap(out/'vectors.npy',mode='w+',dtype=np.float32,shape=(len(rows),args.embedding_dim))
    offset=0;model.eval()
    with torch.inference_mode():
        for x,_ in loader(ds,args,args.seed,False):
            _,z=model(x.to(device));n=len(z)
            arr[offset:offset+n]=z.cpu().numpy();offset+=n
    arr.flush();del arr
    csv_write(out/'index.csv',rows,['id','sha256'])
    json_write(out/'profile.json',{'embedding_dimension':args.embedding_dim,'checkpoint_sha256':sha(out.parent/'best.pt'),'preprocessing':'aspect-preserving RGB white pad','image_size':args.size,'vectors_sha256':sha(out/'vectors.npy'),'index_sha256':sha(out/'index.csv'),'reserved_test_evaluated':False})


def prune_and_compare(model,validation,args,device,out):
    from torch.nn.utils import prune
    params=[(m,'weight') for m in model.modules() if isinstance(m,(nn.Conv2d,nn.Linear))]
    before=evaluation(model,validation,args,device)
    prune.global_unstructured(params,pruning_method=prune.L1Unstructured,amount=args.prune_fraction)
    for m,key in params:
        prune.remove(m,key)
    after=evaluation(model,validation,args,device)
    torch.save(model.state_dict(),out/'pruned.pt')
    weights=sum(m.weight.numel() for m,_ in params)
    zeros=sum(int((m.weight==0).sum()) for m,_ in params)
    json_write(out/'pruning.json',{'before':before,'after':after,'fraction_zero':zeros/weights,'dense_checkpoint_bytes':(out/'best.pt').stat().st_size,'pruned_dense_checkpoint_bytes':(out/'pruned.pt').stat().st_size,'note':'Unstructured zero weights do not imply lower allocated RAM or latency; no sparse deployment claimed.'})


def train(rows,args,out):
    if args.size<32 or args.batch_size<2 or args.embedding_dim<2 or args.epochs<1 or args.patience<1 or args.lr<=0 or not 0<args.mask_ratio<1 or not 0<=args.prune_fraction<1 or not 0<=args.synthetic_fraction<1 or args.pretrain_epochs<1 or args.gan_epochs<1:
        raise ValueError('Invalid training configuration.')
    if args.synthetic_fraction and not args.allow_synthetic:
        raise ValueError('GAN augmentation requires explicit --allow-synthetic.')
    if args.pretrain!='none' and args.synthetic_fraction:
        raise ValueError('Run standalone pretraining and GAN arms before combining them.')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA device unavailable.')
    device=torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    dev=[r for r in rows if r['partition']!='test']
    supervised=[r for r in dev if r['partition']=='train' and r['label']]
    validation=[r for r in dev if r['partition']=='validation']
    unsupervised=[r for r in dev if r['partition']=='train']
    if args.max_train:
        supervised=sampled(supervised,args.max_train,args.cohort_seed)
        unsupervised=sampled(unsupervised,args.max_train,args.cohort_seed)
    if args.max_validation:
        validation=sampled(validation,args.max_validation,args.cohort_seed+1)
    classes={name:i for i,name in enumerate(sorted({r['label'] for r in supervised}))}
    if len(classes)<2 or not any(r['label'] in classes for r in validation):
        raise ValueError('Need at least two training classes and supported validation data.')
    selected={r['id']:r for r in supervised+validation+(unsupervised if args.pretrain!='none' else [])}
    print(f'Verifying {len(selected):,} development images',flush=True)
    for index,r in enumerate(selected.values(),1):
        safe_image(args.image_root,r,check=True)
        if index%10000==0 or index==len(selected):
            print(f'Verified {index:,}/{len(selected):,} images',flush=True)
    seed_all(args.seed)
    model=GlyphCNN(len(classes),args.embedding_dim).to(device)
    tr=Images(supervised,args.image_root,classes,args.size);va=Images(validation,args.image_root,classes,args.size)
    ul=Images(unsupervised,args.image_root,classes,args.size)
    json_write(out/'cohort.json',{'classes':classes,'supervised_train':len(tr),'validation':len(va),'pretrain_pool':len(ul),'torch':str(torch.__version__),'architecture':'GlyphCNN identical layer structure to pg_visual_research.model.GlyphCNN','baseline_code_sha256':sha(Path(__file__).parent/'baseline.py')})
    if not args.resume:
        csv_write(out/'development_cohort.csv',supervised+validation,['id','sha256','label','group','partition'])
    checkpoint=EpochCheckpoint(args,out)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start=time.perf_counter()
    pretrain(model,ul,args,device,out,checkpoint)
    gen=train_gan(tr,args,len(classes),device,out,checkpoint) if args.synthetic_fraction else None
    seed_all(args.seed+100000)
    opt=optimiser(model,args.optimiser,args.lr,args.weight_decay,args.momentum)
    schedule=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=2)
    history=[];best=float('inf');bad=0;best_state=None;previous_seconds=0.
    state=checkpoint.load('supervised')
    if state:
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimiser']);schedule.load_state_dict(state['scheduler'])
        history=state['history'];best=state['best'];bad=state['bad'];best_state=state['best_state'];previous_seconds=state['wall_seconds']
        checkpoint.restore_rng(state)
        torch.save(best_state,out/'best.tmp')
        (out/'best.tmp').replace(out/'best.pt')
    for ep in range(len(history),args.epochs):
        if bad>=args.patience:
            break
        model.train();total=0.;correct=0;count=0;synthetic=0
        e_start=time.perf_counter()
        for x,y in loader(tr,args,args.seed+ep,True):
            x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True)
            if gen is not None:
                n=round(len(x)*args.synthetic_fraction)
                if n:
                    with torch.no_grad():
                        x[:n]=gen(torch.randn(n,gen.z,device=device),y[:n])
                    synthetic+=n
            opt.zero_grad(set_to_none=True)
            logits,_=model(x);loss=F.cross_entropy(logits,y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite supervised objective.')
            loss.backward();opt.step()
            total+=float(loss.detach())*len(y);correct+=int((logits.argmax(dim=1)==y).sum());count+=len(y)
        metrics=evaluation(model,va,args,device)
        val_loss=metrics['loss_supported']
        schedule.step(val_loss)
        entry={'epoch':ep+1,'training_loss':total/count,'training_accuracy':correct/count,'synthetic_training_examples':synthetic,'lr':opt.param_groups[0]['lr'],'seconds':time.perf_counter()-e_start,**metrics}
        history.append(entry);json_write(out/'history.json',history);print(entry,flush=True)
        if val_loss<best:
            best=val_loss;bad=0
            best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            torch.save(best_state,out/'best.tmp')
            (out/'best.tmp').replace(out/'best.pt')
        else:
            bad+=1
        checkpoint.save('supervised',{'model':model.state_dict(),'optimiser':opt.state_dict(),'scheduler':schedule.state_dict(),'history':history,'best':best,'bad':bad,'best_state':best_state,'wall_seconds':previous_seconds+time.perf_counter()-start})
        if bad>=args.patience:
            break
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location=device))
    final=evaluation(model,va,args,device)
    elapsed=previous_seconds+time.perf_counter()-start
    experiment_settings={k:v for k,v in vars(args).items() if k not in ('seed','output','manifest','image_root','gpu_lock','release_sha256','resume','pause_file')}
    signature=hashlib.sha256(json.dumps(experiment_settings,sort_keys=True,default=str).encode()).hexdigest()
    summary={'experiment_signature':signature,'status':'COMPLETED_DEVELOPMENT','optimiser':args.optimiser,'pretrain':args.pretrain,'synthetic_fraction':args.synthetic_fraction,'seed':args.seed,'cohort_seed':args.cohort_seed,'release_sha256':args.release_sha256,'cohort_sha256':sha(out/'development_cohort.csv'),'lr':args.lr,'weight_decay':args.weight_decay,'prune_fraction':args.prune_fraction,'pretrain_epochs':args.pretrain_epochs if args.pretrain!='none' else 0,'gan_epochs':args.gan_epochs if args.synthetic_fraction else 0,'epochs_completed':len(history),'best_epoch':min(history,key=lambda r:r['loss_supported'])['epoch'],'wall_seconds':elapsed,'peak_rss_kib_linux':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'peak_vram_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,'peak_vram_reserved_bytes':torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None,'metrics':final,'reserved_test_evaluated':False}
    if args.export_embeddings:
        save_vectors(model,supervised+validation,Images(supervised+validation,args.image_root,classes,args.size),args,device,out/'embeddings')
    if args.prune_fraction:
        prune_and_compare(model,va,args,device,out)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots();ax.plot([r['epoch'] for r in history],[r['training_loss'] for r in history],label='training');ax.plot([r['epoch'] for r in history],[r['loss_supported'] for r in history],label='validation');ax.legend();ax.set(xlabel='Epoch',ylabel='Cross-entropy');fig.tight_layout();fig.savefig(out/'loss.png',dpi=160);plt.close(fig)
    json_write(out/'summary.json',summary)
    return summary
