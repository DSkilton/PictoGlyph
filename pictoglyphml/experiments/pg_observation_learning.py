"""Compare joint and separate observation embeddings on independently labelled inscription parallels."""
from __future__ import annotations
import argparse
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pictoglyphml.provenance import development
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


class ModalityFusionEncoder(nn.Module):
    """Independent projections and task-trained fusion; source identifiers never enter the model."""
    def __init__(self, image_dim, metadata_dim, neighbour_dim, classes, mode, dimension=256):
        super().__init__()
        self.mode = mode
        self.neighbour_dim = neighbour_dim
        self.dimension = dimension
        self.visual = self.projector(image_dim, dimension)
        self.metadata = self.projector(metadata_dim, dimension)
        self.neighbours = self.projector(neighbour_dim, dimension) if neighbour_dim else None
        self.context = self.projector(2 * dimension + 2, dimension) if neighbour_dim else None
        self.direct = self.projector(image_dim + metadata_dim + neighbour_dim + 2, dimension)
        self.fusion = self.projector(2 * dimension + 2, dimension)
        self.gate = nn.Linear(2 * dimension + 2, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.)
        self.visual_head = nn.Linear(dimension, classes, bias=False)
        self.context_head = nn.Linear(dimension, classes, bias=False)
        self.metadata_head = nn.Linear(dimension, classes, bias=False)
        self.combined_head = nn.Linear(dimension, classes, bias=False)

    @staticmethod
    def projector(inputs, dimension):
        return nn.Sequential(nn.Linear(inputs, dimension), nn.GELU(), nn.Dropout(.1), nn.Linear(dimension, dimension))

    @staticmethod
    def logits(z, head):
        return 20 * F.linear(z, F.normalize(head.weight, dim=1))

    def forward(self, image, metadata, neighbours, metadata_present, neighbour_present):
        mp = metadata_present[:, None].to(image.dtype)
        npresent = neighbour_present[:, None].to(image.dtype)
        available = (metadata_present | neighbour_present)[:, None]
        metadata = metadata * mp
        neighbours = neighbours * npresent
        if self.mode == 'direct':
            z = F.normalize(self.direct(torch.cat((image, metadata, neighbours, mp, npresent), 1)), dim=1)
            return {'combined': z, 'logits': self.logits(z, self.combined_head)}
        v = F.normalize(self.visual(image), dim=1)
        if self.mode == 'visual':
            return {'visual': v, 'combined': v, 'logits': self.logits(v, self.visual_head)}
        m = F.normalize(self.metadata(metadata), dim=1) * mp
        if self.neighbours is not None:
            nv = F.normalize(self.neighbours(neighbours), dim=1) * npresent
            ctx = F.normalize(self.context(torch.cat((m, nv, mp, npresent), 1)), dim=1) * available
        else:
            ctx = m
        if self.mode == 'context':
            result = {'metadata': m, 'context': ctx, 'combined': ctx, 'logits': self.logits(ctx, self.context_head), 'metadata_logits': self.logits(m, self.metadata_head)}
            if self.neighbours is not None: result['neighbours'] = nv
            return result
        features = torch.cat((v, ctx, mp, npresent), 1)
        proposal = F.normalize(self.fusion(features), dim=1)
        result = {'visual': v, 'metadata': m, 'context': ctx, 'visual_logits': self.logits(v, self.visual_head), 'context_logits': self.logits(ctx, self.context_head), 'metadata_logits': self.logits(m, self.metadata_head)}
        if self.neighbours is not None: result['neighbours'] = nv
        if self.mode == 'gated':
            gate = self.gate(features).sigmoid() * available
            proposal = F.normalize((1 - gate) * v + gate * proposal, dim=1)
            result['gate'] = gate
        z = torch.where(available, proposal, v)
        logits = torch.where(available, self.logits(z, self.combined_head), result['visual_logits'])
        return result | {'combined': z, 'logits': logits}


def alignment_loss(visual, context, signatures, groups, labels, present, temperature=.1):
    """Multi-positive pairing objective; equal encoded context is never a negative."""
    ids = torch.where(present)[0]
    if len(ids) < 2:
        return visual.sum() * 0, 0
    v, m = visual[ids], context[ids]
    s, g, y = signatures[ids], groups[ids], labels[ids]
    positives = s[:, None] == s[None, :]
    negatives = ~positives & (g[:, None] != g[None, :]) & (y[:, None] != y[None, :])
    valid = negatives.any(1)
    if not valid.any():
        return visual.sum() * 0, 0
    scores = v @ m.T / temperature
    allowed = positives | negatives
    def direction(z):
        numerator = torch.logsumexp(z.masked_fill(~positives, -torch.inf), 1)
        denominator = torch.logsumexp(z.masked_fill(~allowed, -torch.inf), 1)
        return (denominator - numerator)[valid].mean()
    return (direction(scores) + direction(scores.T)) / 2, int(valid.sum().item())


def _fusion_signatures(metadata, neighbours, metadata_present, neighbour_present):
    rows = np.concatenate((metadata, neighbours, metadata_present[:, None], neighbour_present[:, None]), axis=1)
    return np.unique(rows, axis=0, return_inverse=True)[1].astype(np.int64)


def _fusion_scores(vectors, n, ref_labels, classes):
    scores = vectors[n:] @ vectors[:n].T
    ref = np.asarray(ref_labels)
    return np.stack([scores[:, ref == label].max(1) for label in classes], axis=1)


def alignment_diagnostic(visual, context, signatures, groups, labels, present):
    """Development pairing diagnostic; equal input signatures are positive, not historical ground truth."""
    ids = np.flatnonzero(present)
    signatures, groups, labels = (np.asarray(a)[ids] for a in (signatures, groups, labels))
    scores = visual[ids] @ context[ids].T
    positive = signatures[:,None] == signatures[None,:]
    negative = ~positive & (groups[:,None] != groups[None,:]) & (labels[:,None] != labels[None,:])
    eligible = negative.any(1)
    if not eligible.any(): return {'eligible_queries':0,'reason':'No distinct eligible observed context alternatives'}
    ranks=[];gaps=[];paired=[];other=[];ties=0
    for i in np.flatnonzero(eligible):
        allowed=positive[i]|negative[i]
        best_positive=float(scores[i,positive[i]].max())
        # Worst rank among ties avoids rewarding constant embeddings.
        ranks.append(1+int(np.sum(scores[i,negative[i]]>=best_positive-1e-7)))
        ties+=int(np.sum(np.isclose(scores[i,allowed],scores[i,allowed].max(),atol=1e-7,rtol=0))>1)
        paired.append(float(scores[i,i]));other.append(float(scores[i,negative[i]].mean()));gaps.append(paired[-1]-other[-1])
    return {'eligible_queries':len(ranks),'top_1_conservative':float(np.mean(np.asarray(ranks)==1)),'mrr_conservative':float(np.mean(1/np.asarray(ranks))),'top_score_ties':ties,'mean_paired_cosine':float(np.mean(paired)),'mean_unmatched_cosine':float(np.mean(other)),'mean_pair_gap':float(np.mean(gaps)),'note':'Known encoded context association, not independent historical relevance. Alternatives exclude same page/group or target class.'}


def _fusion_rankings(path, scores, classes, labels, index, n):
    with path.open('x', encoding='utf-8') as stream:
        for i, row in enumerate(scores):
            order = np.argsort(-row, kind='stable')
            matches = np.flatnonzero(np.asarray(classes)[order] == labels[i])
            stream.write(json.dumps({'id': index[n+i]['id'], 'label': labels[i], 'first_rank': int(matches[0])+1 if len(matches) else None, 'candidates': [{'label': classes[j], 'score': float(row[j])} for j in order[:10]]}, allow_nan=False) + '\n')


def run_modality_fusion(output, image, metadata, neighbours, labels, groups, index, n, seeds, epochs, device, dimension=256, batch_size=64, lr=.001, metadata_dropout=.15, late_weight=.25):
    """Fixed-budget development comparison. Matrices are fitted on reference records by the caller."""
    output = Path(output)
    image, metadata, neighbours = (np.asarray(x, dtype=np.float32) for x in (image, metadata, neighbours))
    total = len(labels)
    if not 0 < n < total or len(groups) != total or len(index) != total or any(x.ndim != 2 or len(x) != total or not np.isfinite(x).all() for x in (image, metadata, neighbours)):
        raise ValueError('Invalid modality matrices or partition membership')
    if not image.shape[1] or not metadata.shape[1] or np.any(np.linalg.norm(image, axis=1) == 0) or set(groups[:n]) & set(groups[n:]):
        raise ValueError('Missing image features or groups cross development partitions')
    if len({r['id'] for r in index}) != total or not seeds or len(set(seeds)) != len(seeds) or min(epochs, dimension, batch_size) < 1 or lr <= 0 or not 0 <= metadata_dropout < 1 or not 0 <= late_weight <= 1:
        raise ValueError('Invalid settings or duplicate record identifiers')
    classes = sorted(set(labels[:n]))
    if len(classes) < 2: raise ValueError('Need at least two reference classes')
    image = image / np.linalg.norm(image, axis=1, keepdims=True)
    mp, npresent = np.any(metadata != 0, axis=1), np.any(neighbours != 0, axis=1)
    available = mp | npresent
    signatures = _fusion_signatures(metadata, neighbours, mp, npresent)
    known = np.flatnonzero(available[:n])
    # Preflight: require at least one eligible comparison between different observed feature signatures.
    has_alignment = any(np.any((signatures[known] != signatures[i]) & (np.asarray(groups)[known] != groups[i]) & (np.asarray(labels)[known] != labels[i])) for i in known)
    output.mkdir(parents=True, exist_ok=False)
    c.write_json(output/'vector_index.json', index)
    c.write_json(output/'configuration.json', {'classes': classes, 'reference': n, 'validation': total-n, 'image_dimension': image.shape[1], 'metadata_dimension': metadata.shape[1], 'neighbour_dimension': neighbours.shape[1], 'embedding_dimension': dimension, 'seeds': list(seeds), 'epochs': epochs, 'batch_size': batch_size, 'lr': lr, 'metadata_dropout': metadata_dropout, 'late_weight': late_weight, 'metadata_present_reference': int(mp[:n].sum()), 'metadata_present_validation': int(mp[n:].sum()), 'distinct_present_metadata_reference': len(np.unique(metadata[:n][mp[:n]],axis=0)), 'distinct_available_context_reference': int(len(np.unique(signatures[known]))), 'alignment_eligible': bool(has_alignment), 'implementation_sha256': c.sha(__file__), 'torch': str(torch.__version__), 'device': str(device), 'primary_metric': 'class maximum cosine similarity over reference embeddings; classifier metrics separately', 'note': 'Observed pair discrimination only. Unmatched features are not established historical negatives. No test data, no model selection on validation; fixed final epoch.'})
    np.savez_compressed(output/'input_vectors.npz', visual=image, metadata=metadata, neighbours=neighbours, metadata_present=mp, neighbour_present=npresent)
    with development.fusion(output, labels, groups):
        y = np.asarray([classes.index(label) for label in labels[:n]],dtype=np.int64)
        weights = np.bincount(y, minlength=len(classes)).astype(np.float32)**-.5
        weights = torch.from_numpy(weights).to(device)
        yt = torch.from_numpy(y).to(device)
        group_ids = np.unique(groups, return_inverse=True)[1]
        gt = torch.as_tensor(group_ids[:n], device=device)
        results, classifier_results, diagnostics, skips = [], [], [], {}
        predictions = labels[n:]
        for seed in seeds:
            directory = output/f'seed-{seed}'; directory.mkdir()
            run, classifier, cached, diagnostic = {}, {}, {}, {}
            modes = [('image_only','visual'), ('context_only','context'), ('direct_concat','direct'), ('learned_fusion','fusion'), ('gated_fusion','gated'), ('aligned_fusion','fusion'), ('shuffled_context','fusion')]
            for name, mode in modes:
                if name != 'image_only' and not available[:n].any():
                    skips[name] = 'No available reference context'; continue
                if name == 'aligned_fusion' and not has_alignment:
                    skips[name] = 'No eligible distinct observed context pairs'; continue
                c.seed_all(seed)
                rng = np.random.default_rng(seed)
                order = np.arange(total)
                if name == 'shuffled_context':
                    shuffler = np.random.default_rng(seed+10000)
                    order = np.concatenate((shuffler.permutation(n), n+shuffler.permutation(total-n)))
                mt, nt, mpt, npt, st = (torch.as_tensor(a[order],device=device) for a in (metadata, neighbours, mp, npresent, signatures))
                xt = torch.from_numpy(image).to(device)
                model = ModalityFusionEncoder(image.shape[1], metadata.shape[1], neighbours.shape[1], len(classes), mode, dimension).to(device)
                optimizer = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
                history, aligned_rows = [], 0
                def loss_for(logits, targets, present=None):
                    if present is not None:
                        if not present.any(): return logits.sum()*0
                        logits, targets = logits[present], targets[present]
                    return F.cross_entropy(logits,targets,weight=weights)
                for epoch in range(epochs):
                    model.train(); losses=[]
                    for start in range(0,n,batch_size):
                        if start == 0: perm = rng.permutation(n)
                        ids = torch.as_tensor(perm[start:start+batch_size],device=device)
                        targets = yt[ids]
                        # Common row order and deterministic modality dropout for every arm.
                        keep = torch.as_tensor(np.random.default_rng(seed+epoch*100000+start).random(len(ids)) >= metadata_dropout,device=device)
                        m_present = mpt[ids] & keep
                        n_present = npt[ids] & keep
                        p = m_present | n_present
                        result = model(xt[ids],mt[ids],nt[ids],m_present,n_present)
                        loss = loss_for(result['logits'],targets,p if mode=='context' else None)
                        if mode in ('fusion','gated'):
                            loss = loss + .25*loss_for(result['visual_logits'],targets) + .25*loss_for(result['context_logits'],targets,p)
                        if 'metadata_logits' in result:
                            loss = loss + .25*loss_for(result['metadata_logits'],targets,m_present)
                        if name == 'aligned_fusion':
                            a, count = alignment_loss(result['visual'],result['context'],st[ids],gt[ids],targets,p)
                            loss = loss + .1*a; aligned_rows += count
                        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();losses.append(float(loss.detach()))
                    history.append({'epoch':epoch+1,'mean_training_loss':float(np.mean(losses))})
                model.eval()
                with torch.inference_mode():
                    parts = [model(xt[i:i+batch_size],mt[i:i+batch_size],nt[i:i+batch_size],mpt[i:i+batch_size],npt[i:i+batch_size]) for i in range(0,total,batch_size)]
                    arrays = {key:np.concatenate([part[key].cpu().numpy() for part in parts]) for key in parts[0] if key not in ('visual_logits','context_logits','metadata_logits')}
                z = arrays['combined']; scores = _fusion_scores(z,n,labels[:n],classes)
                logits = arrays.pop('logits')
                run[name] = ranking(scores,classes,predictions);classifier[name] = ranking(logits[n:],classes,predictions)
                cached[name] = z
                folder=directory/name;folder.mkdir()
                np.savez_compressed(folder/'embeddings.npz',**arrays,metadata_present=mp[order],neighbour_present=npresent[order],context_source_row=order)
                c.save(folder/'model.pt',{'model':model.cpu().state_dict(),'mode':mode,'image_dim':image.shape[1],'metadata_dim':metadata.shape[1],'neighbour_dim':neighbours.shape[1],'classes':classes,'dimension':dimension})
                c.write_json(folder/'training.json',{'history':history,'parameters_total':sum(p.numel() for p in model.parameters()),'parameters_with_gradient_last_batch':sum(p.numel() for p in model.parameters() if p.grad is not None),'alignment_anchor_updates':aligned_rows,'changed_context_rows':int(np.sum(signatures!=signatures[order])),'mean_gate_present':float(arrays['gate'][available].mean()) if 'gate' in arrays and available.any() else None})
                if 'visual' in arrays and 'context' in arrays:
                    # Shuffled rows are not genuine associations; omit their pairing diagnostic.
                    if name != 'shuffled_context':
                        diagnostic[name]=alignment_diagnostic(arrays['visual'][n:],arrays['context'][n:],signatures[n:],groups[n:],labels[n:],available[n:])
                        c.write_json(folder/'alignment_diagnostic.json',diagnostic[name])
                _fusion_rankings(folder/'rankings.jsonl',scores,classes,predictions,index,n)
                print(f'{seed} {name}: cosine MRR={run[name]["mrr"]:.4f}, classifier MRR={classifier[name]["mrr"]:.4f}',flush=True)
            if 'context_only' in cached:
                vs = cached['image_only'][n:] @ cached['image_only'][:n].T
                cs = cached['context_only'][n:] @ cached['context_only'][:n].T
                w = late_weight*(available[n:,None] & available[None,:n])
                pair_scores = (1-w)*vs+w*cs
                ref = np.asarray(labels[:n]);scores=np.stack([pair_scores[:,ref==label].max(1) for label in classes],axis=1)
                run['late_fusion'] = ranking(scores,classes,predictions)
                _fusion_rankings(directory/'late_fusion_rankings.jsonl',scores,classes,predictions,index,n)
            results.append(run);classifier_results.append(classifier);diagnostics.append(diagnostic)
            c.write_json(directory/'comparison.json',{'cosine':run,'classifier':classifier})
        def aggregate(runs):
            return {name:{key:{'mean':float(np.mean([r[name][key] for r in runs])),'std':float(np.std([r[name][key] for r in runs],ddof=1 if len(runs)>1 else 0))} for key in ('top_1','top_5','top_10','mrr','macro_top_1')} for name in runs[0]}
        summary = {'per_seed':results,'aggregate':aggregate(results),'classifier_per_seed':classifier_results,'classifier_aggregate':aggregate(classifier_results),'alignment_diagnostics_per_seed':diagnostics,'skipped':skips,'reference':n,'validation':total-n,'partition':'development_validation','training_budget':'fixed epochs, same batches; model size and auxiliary losses differ','note':'Context-only rows with absent evidence can tie; use tie counts and availability audit. Gate values are interpolation coefficients, not causal feature importance.'}
        c.write_json(output/'summary.json',summary)
        return summary


def fusion_plots(output, seed):
    from . import pg_observation_views as views
    output = Path(output)
    index = json.loads((output/'vector_index.json').read_text())
    directory = output/'projections'; directory.mkdir()
    records = [{'id':r['id'], 'label':r['label'], 'partition':r['partition']} for r in index]
    skipped = {}
    for arm in ('learned_fusion','aligned_fusion','gated_fusion'):
        path = output/f'seed-{seed}'/arm/'embeddings.npz'
        if not path.exists(): continue
        with np.load(path,allow_pickle=False) as z:
            for key in ('visual','metadata','context','combined'):
                if key not in z: continue
                matrix=z[key]; keep=np.linalg.norm(matrix,axis=1)>0
                name=f'{arm}_{key}'
                if keep.sum()<4 or len(np.unique(matrix[keep],axis=0))<4:
                    skipped[name]='Fewer than four distinct available vectors';continue
                for method in ('pca','umap','tsne'):
                    try: views.projection(directory,name,matrix[keep],[r for r,k in zip(records,keep) if k],seed,1500,method,'label','both')
                    except (ValueError,ImportError) as exc: skipped[f'{name}_{method}']=str(exc)
    views.write_index(directory)
    c.write_json(directory/'skipped.json',skipped)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--provenance-criteria', type=Path, help='Ordered validation criteria JSON for a future decision')
    p.add_argument('--observations',type=Path,required=True);p.add_argument('--embeddings',type=Path,required=True);p.add_argument('--relevance',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='auto');p.add_argument('--seeds',type=int,nargs='+',default=[17,42,73]);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--lr',type=float,default=.001);p.add_argument('--metadata-dropout',type=float,default=.15);p.add_argument('--late-weight',type=float,default=.25);p.add_argument('--baseline-only',action='store_true',help='Write deterministic baseline results and stop before neural training');p.add_argument('--attention',action='store_true');p.add_argument('--ablation',action='store_true',help='Also train joint layout-only and shuffled historical-context controls');p.add_argument('--no-tensorboard',action='store_true');p.add_argument('--modality-fusion',action='store_true',help='Run fixed-budget separate modality fusion on a reviewed release');p.add_argument('--fusion-dimension',type=int,default=256);p.add_argument('--fusion-plots',action='store_true');c.epoch_args(p);args=p.parse_args();c.validate_epochs(args)
    criteria = vars(args).pop('provenance_criteria')
    if args.batch_size<1 or args.lr<=0 or not 0<=args.metadata_dropout<1 or not 0<=args.late_weight<=1 or len(set(args.seeds))!=len(args.seeds):p.error('Invalid training settings')
    obs,vectors,profile=e.load(args.embeddings,args.observations);obs=sorted(obs,key=lambda r:(r['partition']!='reference',r['observation_id']));mapping=validate_relevance(obs,c.read_csv(args.relevance));n=sum(r['partition']=='reference' for r in obs);groups=[mapping[r['observation_id']]['parallel_group'] for r in obs]
    shared,individual=f.fit(obs[:n]);data=[f.arrays(r,vectors,shared,individual) for r in obs]
    historical_available=any(np.any(s) or np.any(m[:,:-4]) for _,m,s in data[:n])
    if not historical_available and not args.baseline_only:raise ValueError('No usable independently sourced historical metadata in reference records; audit first')
    device=torch.device(args.device if args.device!='auto' else 'cuda' if torch.cuda.is_available() else 'cpu');args.output.mkdir(parents=True,exist_ok=False)
    c.write_json(args.output/'configuration.json',{'provenance_schema':1,'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'profile':profile,'relevance_sha256':c.sha(args.relevance),'shared_encoder':shared.profile(),'individual_encoder':individual.profile(),'reference':n,'validation':len(obs)-n,'historical_metadata_available':bool(historical_available),'implementation_sha256':{p.name:c.sha(p) for p in Path(__file__).parent.glob('pg_*.py')},'device':str(device),'note':'Relevance is a reviewer-supplied assertion, not independently validated by code. Development validation only; no final test.'})
    c.write_json(args.output/'vector_index.json',[{'observation_id':r['observation_id'],'revision_sha256':r['revision_sha256'],'partition':r['partition'],'relevance':mapping[r['observation_id']]} for r in obs])
    with development.observations(args.output, criteria) as elapsed:
        raw={mode:raw_vectors(data,mode) for mode in ('visual','metadata','layout','context')};raw_scores={k:z[n:]@z[:n].T for k,z in raw.items()};w=args.late_weight
        baseline={k:ranking(s,groups[:n],groups[n:]) for k,s in raw_scores.items()};late_raw=(1-w)*raw_scores['visual']+w*raw_scores['context'];baseline['late_raw']=ranking(late_raw,groups[:n],groups[n:]);c.write_json(args.output/'baseline.json',baseline)
        np.savez_compressed(args.output/'baseline_vectors.npz',**raw)
        for name,scores in raw_scores.items():record_rankings(args.output/f'baseline_{name}_rankings.jsonl',scores,obs,groups,n)
        record_rankings(args.output/'baseline_late_rankings.jsonl',late_raw,obs,groups,n,{'visual':raw_scores['visual'],'context_layout':raw_scores['context']})
        print(json.dumps(baseline,indent=2),flush=True)
        if args.baseline_only:return
        if args.modality_fusion:
            manifest=json.loads((args.observations/'manifest.json').read_text())
            if not manifest.get('review_gate_passed') or any(not r.get('artefact_id') for r in obs):raise ValueError('Modality fusion requires a reviewed release with artefact IDs')
            image=np.stack([f.pooled(x) for x,_,_ in data]);meta=np.stack([np.concatenate((m[:,:-4].mean(0),s)) for _,m,s in data])
            index=[{'id':r['observation_id'],'revision_sha256':r['revision_sha256'],'label':g,'partition':r['partition'],'artefact_id':r['artefact_id']} for r,g in zip(obs,groups)]
            target=args.output/'modality_fusion'
            result=run_modality_fusion(target,image,meta,np.zeros((len(obs),0),np.float32),groups,[r['artefact_id'] for r in obs],index,n,args.seeds,args.epochs,device,args.fusion_dimension,args.batch_size,args.lr,args.metadata_dropout,args.late_weight)
            c.write_json(args.output/'summary.json',{'modality_fusion':result,'note':'New development models; existing frozen evaluator does not support these architectures.'})
            if args.fusion_plots:fusion_plots(target,args.seeds[0])
            return
        results=[]
        for seed in args.seeds:
            started = time.monotonic_ns()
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
            elapsed[seed] = (time.monotonic_ns() - started) // 1_000_000
        c.summarise(args.output,results)

if __name__=='__main__':main()
