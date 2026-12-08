"""Domain-incremental and cross-script training with bounded replay and optional experts."""
import numpy as np
import torch
from . import pg_research_common as c
from . import pg_experts as experts


def domains(data,args):
    field='script' if args.domain=='script' else 'style'
    labels=np.asarray([r.get(field,'').strip() for r in data.rows]); ref=labels[:data.n]
    names=sorted({v for v in ref if c.present(v) and (labels[data.n:]==v).any()})
    if args.order:
        if len(set(args.order))!=len(args.order) or any(v not in names for v in args.order): raise ValueError(f'Invalid order; supported domains: {names}')
        names=args.order
    if len(names)<2: raise ValueError(f'Need two independently represented {field} domains; MMM alone supports style, not cross-script learning')
    return names,labels


def memory(data,ids,cap,rng):
    if not len(ids): return np.asarray([],dtype=int)
    y=data.y[data.subset(ids)].cpu().numpy(); classes=rng.permutation(np.unique(y)); pools=[list(rng.permutation(ids[y==label])) for label in classes]; out=[]
    while len(out)<cap and any(pools):
        for p in pools:
            if p and len(out)<cap: out.append(p.pop())
    return np.asarray(out,dtype=int)


@torch.no_grad()
def evaluate(model,data,names,labels,seen):
    q=np.flatnonzero(np.isin(labels[data.n:],names))+data.n; _,logits,gates=c.encode(model,data,q)
    seen_ref=np.flatnonzero(np.isin(labels[:data.n],seen)); candidates=np.unique(data.y[data.subset(seen_ref)].cpu().numpy())
    per={}; label_names=data.labels
    for name in names:
        mask=labels[q]==name; qi=q[mask]; target=data.y[data.subset(qi)]; own=np.flatnonzero(labels[:data.n]==name); own_classes=np.unique(data.y[data.subset(own)].cpu().numpy()); idx=data.subset(np.flatnonzero(mask))
        per[name]=c.metrics(logits[idx][:,data.subset(own_classes)],target,own_classes,[label_names[i] for i in qi])
    mask=np.isin(labels[q],seen); idx=data.subset(np.flatnonzero(mask)); qi=q[mask]
    global_metrics=c.metrics(logits[idx][:,data.subset(candidates)],data.y[data.subset(qi)],candidates,[label_names[i] for i in qi])
    if gates is not None: global_metrics['gate_mean']=gates[idx].mean(0).cpu().tolist()
    return {'fixed_domain_candidates':per,'global_seen_candidates':global_metrics}


def train(data,args,names,labels,seed,arm):
    c.seed_all(seed); rng=torch.Generator().manual_seed(seed); mem_rng=np.random.default_rng(seed+500)
    is_moe=arm.startswith('moe'); replay=arm.endswith('replay'); mixed=arm=='mixed'; independent=arm=='independent'
    kind='moe' if is_moe else 'dense'
    model=experts.build(data,kind,args.experts); opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.001)
    rec=c.Recorder(args.output/f'seed-{seed}'/arm,args); history=[]; seen=[]; previous=np.asarray([],dtype=int); best=-1.
    all_ids=np.flatnonzero(np.isin(labels[:data.n],names)); epoch=0
    try:
        for stage,name in enumerate(names,1):
            if independent:
                c.seed_all(seed+stage); model=experts.build(data,kind,args.experts); opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.001)
            seen.append(name); new=np.flatnonzero(labels[:data.n]==name); current=all_ids if mixed else new
            buf=previous if replay else np.asarray([],dtype=int)
            w=c.balanced_weights(data,current); bw=c.balanced_weights(data,buf) if len(buf) else None
            c.write_json(rec.directory/f'stage-{stage}-sampling.json',{'domain':name,'current_rows':len(current),'replay_rows':len(buf),'replay_sha256':[data.rows[i]['sha256'] for i in buf],'replay_ratio':args.replay_ratio if len(buf) else 0})
            for _ in range(args.epochs_per_stage):
                epoch+=1; model.train(); losses=[]
                for _ in range(args.steps):
                    old=int(round(args.batch_size*args.replay_ratio)) if len(buf) else 0; old=min(old,args.batch_size-1)
                    batch=c.sample(data,current,w,args.batch_size-old,rng)
                    if old: batch=torch.cat((batch,c.sample(data,buf,bw,old,rng)))
                    losses.append(experts.step(model,data,batch,args,opt))
                print(f'{seed} {arm} stage={stage}/{len(names)} {name} epoch={epoch} loss={np.mean(losses):.4f}',flush=True)
                rec.record(epoch,{'stage':stage,'domain':name,'loss':float(np.mean(losses)),'optimizer_updates':epoch*args.steps})
                rec.checkpoint('latest.pt',model,opt,epoch=epoch,stage=stage,domain=name)
            scores=evaluate(model,data,names,labels,seen)
            stage_result={'stage':stage,'domain':name,'seen':list(seen),'evaluation':scores}; history.append(stage_result)
            c.write_json(rec.directory/'stage_metrics.json',history)
            rec.checkpoint(f'stage-{stage}.pt',model,opt,epoch=epoch,**stage_result)
            if stage==len(names) and scores['global_seen_candidates']['mrr']>best:
                best=scores['global_seen_candidates']['mrr']; rec.checkpoint('best.pt',model,opt,epoch=epoch,**stage_result)
            if replay: previous=memory(data,np.concatenate((buf,new)),args.memory_size,mem_rng)
        final=history[-1]['evaluation']; forgetting={}
        for i,name in enumerate(names[:-1]):
            vals=[h['evaluation']['fixed_domain_candidates'][name]['top_1'] for h in history[i:]]
            forgetting[name]=max(vals)-vals[-1]
        c.write_json(rec.directory/'result.json',{'final':final,'forgetting_top1':forgetting,'mean_forgetting':float(np.mean(list(forgetting.values()))) if forgetting else None,'parameters':experts.parameters(model),'optimizer_updates':epoch*args.steps,'note':'Independent arm resets model each stage; compare its per-domain result immediately after learning that domain, not final forgetting.'})
        return final['global_seen_candidates']
    finally: rec.close()


def main():
    p=c.parser(__doc__); p.add_argument('--domain',choices=('style','script'),default='style'); p.add_argument('--order',nargs='+'); p.add_argument('--epochs-per-stage',type=int,default=5); p.add_argument('--steps',type=int,default=40); p.add_argument('--replay-ratio',type=float,default=0.3); p.add_argument('--memory-size',type=int,default=2048); p.add_argument('--experts',type=int,default=4); p.add_argument('--balance-penalty',type=float,default=0.05); p.add_argument('--arms',nargs='+',choices=('mixed','sequential','sequential_replay','moe_sequential','moe_replay','independent'),default=['mixed','sequential','sequential_replay','moe_sequential','moe_replay','independent'])
    args=p.parse_args()
    if min(args.epochs_per_stage,args.steps,args.memory_size)<1 or args.experts<2 or not 0<args.replay_ratio<1 or args.balance_penalty<0 or len(set(args.arms))!=len(args.arms): p.error('Invalid continual configuration')
    data=c.initialise(args); names,labels=domains(data,args)
    c.write_json(args.output/'domains.json',{'field':args.domain,'order':names,'order_basis':'explicit user order' if args.order else 'alphabetical reproducible order, not difficulty','coverage':{v:{'reference':int((labels[:data.n]==v).sum()),'validation':int((labels[data.n:]==v).sum())} for v in names},'excluded_reference':int((~np.isin(labels[:data.n],names)).sum()),'excluded_validation':int((~np.isin(labels[data.n:],names)).sum()),'note':'Fixed candidate sets per domain for forgetting; all seen candidate classes for global metric. All arms use identical update counts. Mixed sees all domains from start; independent resets each stage.'})
    results=[{arm:train(data,args,names,labels,seed,arm) for arm in args.arms} for seed in args.seeds]
    c.summarise(args.output,results)
    if 'independent' in args.arms:
        import json
        report={}
        for seed in args.seeds:
            root=args.output/f'seed-{seed}'
            base=json.loads((root/'independent'/'stage_metrics.json').read_text())
            report[str(seed)]={}
            for arm in args.arms:
                if arm in ('mixed','independent'): continue
                hist=json.loads((root/arm/'stage_metrics.json').read_text())
                report[str(seed)][arm]={name: hist[i]['evaluation']['fixed_domain_candidates'][name]['top_1']-base[i]['evaluation']['fixed_domain_candidates'][name]['top_1'] for i,name in enumerate(names)}
        c.write_json(args.output/'transfer_vs_independent.json',{'top1_delta_by_domain_and_seed':report,'note':'Positive values suggest benefit from preceding stages versus training target alone at equal target-stage update budget. Replay replaces some target examples; total historical compute is not matched to independent target only.'})


if __name__=='__main__': main()
