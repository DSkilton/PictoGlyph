"""Compare joint and separate observation embeddings on independently labelled inscription parallels."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import pg_research_common as c
from . import pg_observation_embeddings as e
from . import pg_observation_features as f


def validate_relevance(observations, rows):
    mapping={}
    for r in rows:
        oid=r['observation_id']
        if oid in mapping or not all(str(r.get(k,'')).strip() for k in ('observation_id','parallel_group','reviewer','evidence')):raise ValueError('Duplicate or incomplete independent relevance row')
        mapping[oid]=r
    wanted={r['observation_id'] for r in observations}
    if set(mapping)!=wanted:raise ValueError('Relevance CSV must cover exactly the reviewed eligible reference and validation observations; exclude test rows')
    if any(r['grouping_status']!='REVIEWED' or r['partition'] not in ('reference','validation') for r in observations):raise ValueError('Provisional observations cannot train a model')
    ref=[mapping[r['observation_id']]['parallel_group'] for r in observations if r['partition']=='reference']
    val=[mapping[r['observation_id']]['parallel_group'] for r in observations if r['partition']=='validation']
    if len(set(ref))<2 or not val or len(set(ref)&set(val))<2:raise ValueError('Need at least two independently documented reference groups represented in validation')
    return mapping


def ranking(scores, ref_groups, val_groups):
    ranks=[];ties=0
    for scores_i,label in zip(scores,val_groups):
        order=np.argsort(-scores_i,kind='stable'); match=np.flatnonzero(np.asarray(ref_groups)[order]==label)
        ranks.append(int(match[0])+1 if len(match) else 0);ties+=int(np.sum(np.isclose(scores_i,scores_i.max(),rtol=0,atol=1e-7))>1)
    r=np.asarray(ranks);vg=np.asarray(val_groups)
    return {'queries':len(r),'unsupported':int((r==0).sum()),'top_score_tied_queries':ties,**{f'top_{k}':float(((r>0)&(r<=k)).mean()) for k in (1,5,10)},'mrr':float(np.mean(1/np.where(r>0,r,np.inf))),'macro_top_1':float(np.mean([(r[vg==g]==1).mean() for g in np.unique(vg)]))}


def record_rankings(path,scores,observations,groups,n,components=None):
    with Path(path).open('x',encoding='utf-8') as out:
        for i,row in enumerate(scores):
            order=np.argsort(-row,kind='stable');matches=np.flatnonzero(np.asarray(groups[:n])[order]==groups[n+i]);candidates=[]
            for j in order[:10]:
                item={'observation_id':observations[j]['observation_id'],'revision_sha256':observations[j]['revision_sha256'],'score':float(row[j]),'relevant':groups[j]==groups[n+i]}
                if components:item['component_scores']={k:float(v[i,j]) for k,v in components.items()}
                candidates.append(item)
            out.write(json.dumps({'query_observation_id':observations[n+i]['observation_id'],'query_revision':observations[n+i]['revision_sha256'],'first_relevant_rank':int(matches[0])+1 if len(matches) else None,'candidates':candidates},allow_nan=False)+'\n')


def raw_vectors(data, mode):
    result=[]
    for x,m,s in data:
        if mode=='visual':v=f.pooled(x)
        elif mode=='metadata':v=f.pooled(np.concatenate((m[:,:-4].mean(0),s)))
        elif mode=='layout':v=f.pooled(m[:,-4:].mean(0))
        else:v=f.pooled(np.concatenate((m.mean(0),s)))
        result.append(v)
    return np.stack(result)


class ObservationEncoder(nn.Module):
    def __init__(self,xd,md,sd,classes,mode,attention=False):
        super().__init__();self.mode=mode
        dim={'visual':xd,'context':md+sd,'joint':xd+md+sd}[mode]
        self.body=nn.Sequential(nn.Linear(dim,256),nn.GELU(),nn.Dropout(.15),nn.Linear(256,128))
        self.attention=nn.Sequential(nn.Linear(128,32),nn.Tanh(),nn.Linear(32,1)) if attention else None
        self.head=nn.Linear(128,classes,bias=False)

    def forward(self,x,m,s,mask,drop=0.):
        if drop and self.training:
            # Drop historical metadata only; retain relative layout.
            keep=(torch.rand((len(x),1,1),device=x.device)>=drop).to(x.dtype)
            m=torch.cat((m[:,:,:-4]*keep,m[:,:,-4:]),dim=-1);s=s*keep.squeeze(1)
        context=torch.cat((m,s[:,None,:].expand(-1,x.shape[1],-1)),dim=-1)
        inp=x if self.mode=='visual' else context if self.mode=='context' else torch.cat((x,context),dim=-1)
        z=self.body(inp)
        if self.attention is None:weights=mask.float()/mask.sum(1,keepdim=True)
        else:weights=self.attention(z).squeeze(-1).masked_fill(~mask,-torch.inf).softmax(1)
        z=F.normalize((z*weights[:,:,None]).sum(1),dim=1)
        return z,20*F.linear(z,F.normalize(self.head.weight,dim=1))


def collate(data,ids,device):
    batch=[data[i] for i in ids];length=max(len(x) for x,_,_ in batch)
    x=np.zeros((len(batch),length,batch[0][0].shape[1]),np.float32);m=np.zeros((len(batch),length,batch[0][1].shape[1]),np.float32);mask=np.zeros((len(batch),length),bool)
    for i,(v,a,_) in enumerate(batch):x[i,:len(v)]=v;m[i,:len(v)]=a;mask[i,:len(v)]=True
    return tuple(torch.from_numpy(v).to(device) for v in (x,m,np.stack([s for _,_,s in batch]),mask))


@torch.no_grad()
def infer(model,data,device,batch_size):
    model.eval();return np.concatenate([model(*collate(data,list(range(i,min(i+batch_size,len(data)))),device))[0].cpu().numpy() for i in range(0,len(data),batch_size)])


def train(args,data,groups,n,seed,mode,name,device,attention=False):
    c.seed_all(seed);rng=np.random.default_rng(seed);classes=sorted(set(groups[:n]));ids={g:i for i,g in enumerate(classes)};targets=np.array([ids[g] for g in groups[:n]])
    counts=Counter(targets);weights=np.array([1/counts[t] for t in targets]);weights=weights/weights.sum()
    x,m,s=data[0];model=ObservationEncoder(x.shape[1],m.shape[1],len(s),len(classes),mode,attention).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=args.lr_patience,factor=.5,threshold=args.min_delta,threshold_mode='abs',min_lr=1e-6)
    stop=c.Stopper(args.patience,args.min_delta);rec=c.Recorder(args.output/f'seed-{seed}'/name,args)
    try:
        for epoch in range(1,args.epochs+1):
            model.train();losses=[]
            selected=rng.choice(n,size=n,replace=True,p=weights)
            for i in range(0,n,args.batch_size):
                batch=selected[i:i+args.batch_size];_,logits=model(*collate(data,batch.tolist(),device),drop=args.metadata_dropout)
                loss=F.cross_entropy(logits,torch.as_tensor(targets[batch],device=device));opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
            z=infer(model,data,device,args.batch_size);val=ranking(z[n:]@z[:n].T,groups[:n],groups[n:]);improved,finished=stop.update(val['mrr'],epoch)
            if not args.fixed_budget:scheduler.step(val['mrr'])
            rec.record(epoch,{'loss':float(np.mean(losses)),'validation':val,'lr':opt.param_groups[0]['lr']})
            rec.checkpoint('latest.pt',model,opt,epoch=epoch,validation=val,scheduler=scheduler.state_dict())
            if improved:rec.checkpoint('best.pt',model,opt,epoch=epoch,validation=val,scheduler=scheduler.state_dict())
            print(f'{seed} {name} epoch={epoch} MRR={val["mrr"]:.4f}',flush=True)
            if finished and not args.fixed_budget:break
        if not args.fixed_budget:model.load_state_dict(torch.load(rec.directory/'best.pt',map_location=device,weights_only=True)['model'])
        z=infer(model,data,device,args.batch_size);result=ranking(z[n:]@z[:n].T,groups[:n],groups[n:]);np.save(rec.directory/'observation_vectors.npy',z)
        c.write_json(rec.directory/'result.json',{'metrics':result,'best_epoch':stop.epoch,'epochs_ran':epoch,'selection':'last fixed-budget epoch' if args.fixed_budget else 'best validation MRR'})
        return z,result
    finally:rec.close()


def ablation_data(data,n,seed,shuffle=False):
    if not shuffle:
        return [(x,np.concatenate((np.zeros_like(m[:,:-4]),m[:,-4:]),axis=1),np.zeros_like(s)) for x,m,s in data]
    rng=np.random.default_rng(seed);result=[]
    for part in (data[:n],data[n:]):
        shared=[s for _,_,s in part];shared=[shared[i] for i in rng.permutation(len(shared))]
        signs=np.concatenate([m[:,:-4] for _,m,_ in part]);signs=signs[rng.permutation(len(signs))]
        offset=0
        for (x,m,_),s in zip(part,shared):
            result.append((x,np.concatenate((signs[offset:offset+len(m)],m[:,-4:]),axis=1),s));offset+=len(m)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--observations',type=Path,required=True);p.add_argument('--embeddings',type=Path,required=True);p.add_argument('--relevance',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='auto');p.add_argument('--seeds',type=int,nargs='+',default=[17,42,73]);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--lr',type=float,default=.001);p.add_argument('--metadata-dropout',type=float,default=.15);p.add_argument('--late-weight',type=float,default=.25);p.add_argument('--baseline-only',action='store_true',help='Write deterministic baseline results and stop before neural training');p.add_argument('--attention',action='store_true');p.add_argument('--ablation',action='store_true',help='Also train joint layout-only and shuffled historical-context controls');p.add_argument('--no-tensorboard',action='store_true');c.epoch_args(p);args=p.parse_args();c.validate_epochs(args)
    if args.batch_size<1 or args.lr<=0 or not 0<=args.metadata_dropout<1 or not 0<=args.late_weight<=1 or len(set(args.seeds))!=len(args.seeds):p.error('Invalid training settings')
    obs,vectors,profile=e.load(args.embeddings,args.observations);obs=sorted(obs,key=lambda r:(r['partition']!='reference',r['observation_id']));mapping=validate_relevance(obs,c.read_csv(args.relevance));n=sum(r['partition']=='reference' for r in obs);groups=[mapping[r['observation_id']]['parallel_group'] for r in obs]
    shared,individual=f.fit(obs[:n]);data=[f.arrays(r,vectors,shared,individual) for r in obs]
    historical_available=any(np.any(s) or np.any(m[:,:-4]) for _,m,s in data[:n])
    if not historical_available and not args.baseline_only:raise ValueError('No usable independently sourced historical metadata in reference records; audit first')
    device=torch.device(args.device if args.device!='auto' else 'cuda' if torch.cuda.is_available() else 'cpu');args.output.mkdir(parents=True,exist_ok=False)
    c.write_json(args.output/'configuration.json',{'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'profile':profile,'relevance_sha256':c.sha(args.relevance),'shared_encoder':shared.profile(),'individual_encoder':individual.profile(),'reference':n,'validation':len(obs)-n,'historical_metadata_available':bool(historical_available),'implementation_sha256':{p.name:c.sha(p) for p in Path(__file__).parent.glob('pg_*.py')},'device':str(device),'note':'Relevance is a reviewer-supplied assertion, not independently validated by code. Development validation only; no final test.'})
    c.write_json(args.output/'vector_index.json',[{'observation_id':r['observation_id'],'revision_sha256':r['revision_sha256'],'partition':r['partition'],'relevance':mapping[r['observation_id']]} for r in obs])
    raw={mode:raw_vectors(data,mode) for mode in ('visual','metadata','layout','context')};raw_scores={k:z[n:]@z[:n].T for k,z in raw.items()};w=args.late_weight
    baseline={k:ranking(s,groups[:n],groups[n:]) for k,s in raw_scores.items()};late_raw=(1-w)*raw_scores['visual']+w*raw_scores['context'];baseline['late_raw']=ranking(late_raw,groups[:n],groups[n:]);c.write_json(args.output/'baseline.json',baseline)
    np.savez_compressed(args.output/'baseline_vectors.npz',**raw)
    for name,scores in raw_scores.items():record_rankings(args.output/f'baseline_{name}_rankings.jsonl',scores,obs,groups,n)
    record_rankings(args.output/'baseline_late_rankings.jsonl',late_raw,obs,groups,n,{'visual':raw_scores['visual'],'context_layout':raw_scores['context']})
    print(json.dumps(baseline,indent=2),flush=True)
    if args.baseline_only:return
    results=[]
    for seed in args.seeds:
        visual,vm=train(args,data,groups,n,seed,'visual','visual',device);context,cm=train(args,data,groups,n,seed,'context','context',device);joint,jm=train(args,data,groups,n,seed,'joint','joint_mean',device)
        vs=visual[n:]@visual[:n].T;cs=context[n:]@context[:n].T;late_scores=(1-w)*vs+w*cs;late=ranking(late_scores,groups[:n],groups[n:]);result={'learned_visual':vm,'learned_context_layout':cm,'learned_joint':jm,'learned_late':late}
        for name,scores in [('visual',vs),('context',cs),('joint_mean',joint[n:]@joint[:n].T)]:record_rankings(args.output/f'seed-{seed}'/name/'rankings.jsonl',scores,obs,groups,n)
        record_rankings(args.output/f'seed-{seed}'/'late_rankings.jsonl',late_scores,obs,groups,n,{'visual':vs,'context_layout':cs})
        if args.attention:
            z,result['learned_joint_attention']=train(args,data,groups,n,seed,'joint','joint_attention',device,True)
            record_rankings(args.output/f'seed-{seed}'/'joint_attention'/'rankings.jsonl',z[n:]@z[:n].T,obs,groups,n)
        if args.ablation:
            z,result['learned_joint_layout_only']=train(args,ablation_data(data,n,seed),groups,n,seed,'joint','joint_layout_only',device)
            record_rankings(args.output/f'seed-{seed}'/'joint_layout_only'/'rankings.jsonl',z[n:]@z[:n].T,obs,groups,n)
            shuffled=ablation_data(data,n,seed,True)
            changed=sum(not (np.array_equal(m,a) and np.array_equal(s,b)) for (_,m,s),(_,a,b) in zip(data,shuffled))
            c.write_json(args.output/f'seed-{seed}'/'shuffle_audit.json',{'changed_observations':changed,'total':len(data),'note':'Historical shared rows and individual sign rows shuffled separately within each partition; layout unchanged.'})
            z,result['learned_joint_shuffled']=train(args,shuffled,groups,n,seed,'joint','joint_shuffled',device)
            record_rankings(args.output/f'seed-{seed}'/'joint_shuffled'/'rankings.jsonl',z[n:]@z[:n].T,obs,groups,n)
        c.write_json(args.output/f'seed-{seed}'/'comparison.json',result);results.append(result)
    c.summarise(args.output,results)

if __name__=='__main__':main()
