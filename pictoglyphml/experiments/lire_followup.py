"""Frozen sequence checkpoints: development geometry and explicitly authorised holdout evaluation."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import normalize
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pictoglyphml.training.sequence import pilot, statistical
from pictoglyphml.experiments.lire_geometry import representations

SEEDS = (17, 42, 73)
TASKS = ('next', 'restore')
MODES = ('missing', 'genuine', 'shuffled')
RELEASE_SHA = 'd60ddb3d59c9312d4924930df7b0c16c266b0d0269dcddf71bba64ce35d7c46c'
APPROVAL_SHA = '2b5e286f4857953c81b56717adf945e646ade06c0bc848745e696a85fe0349ce'


class FrozenTransformer(nn.Module):
    def __init__(self, size, context_width, positions, width, heads):
        super().__init__()
        self.token = nn.Embedding(size, width)
        self.position = nn.Parameter(torch.zeros(1, positions, width))
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, width*2, batch_first=True, dropout=.1), num_layers=2, enable_nested_tensor=False)
        self.context = nn.Linear(context_width, width)
        self.head = nn.Linear(width*2, size-2)

    def hidden(self, x):
        return self.encoder(self.token(x) + self.position).mean(1)

    def forward(self, x, c):
        return self.head(torch.cat((self.hidden(x), self.context(c)), 1))


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def write_csv(path, rows):
    if not rows:
        raise ValueError('No output rows')
    with Path(path).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def checked_release(release, approval):
    if pilot.digest(release) != RELEASE_SHA or pilot.digest(approval) != APPROVAL_SHA:
        raise ValueError('Expected the original frozen LIRE pilot')
    return pilot.load_release(release, approval)


def freeze(release, approval, neural, output):
    rows = checked_release(release, approval)
    train = [r for r in rows if r['partition']=='train']
    vocab = pilot.vocabulary(train)
    _, cv = pilot.context_encoder(train)
    source = pilot.digest(Path(pilot.__file__))
    jobs = []
    for task in TASKS:
        for seed in SEEDS:
            folder = neural/f'{task}-seed-{seed}'
            summary = read_json(folder/'summary.json')
            protocol = summary['protocol']
            if summary['release_sha256'] != RELEASE_SHA or summary['approval_sha256'] != APPROVAL_SHA or summary['code_sha256'] != source or summary['test_evaluated'] is not False or summary['vocabulary'] != vocab or summary['context_vocabulary'] != cv:
                raise ValueError(f'Checkpoint provenance mismatch: {folder}')
            if any(protocol[k] != v for k,v in {'task':task,'seed':seed,'window':8,'width':128,'heads':4,'batch':256,'epochs':20,'patience':5,'lr':.001}.items()):
                raise ValueError('Unexpected original protocol')
            targets = sum(len(r['signs'])-(2 if task=='restore' else 1) for r in rows if r['partition']=='validation')
            for mode in MODES:
                metric = summary['results'][mode]
                history = read_json(folder/f'{mode}-history.json')
                best = min(history, key=lambda r:r['nll_supported'])
                if metric['targets'] != targets or metric['epoch'] != best['epoch'] or metric['nll_supported'] != best['nll_supported']:
                    raise ValueError('Invalid validation selection evidence')
                checkpoint = folder/f'{mode}.pt'
                jobs.append({'task':task,'seed':seed,'mode':mode,'checkpoint':str(checkpoint.resolve()),'sha256':pilot.digest(checkpoint),'summary':str((folder/'summary.json').resolve()),'summary_sha256':pilot.digest(folder/'summary.json'),'validation':metric})
    plan = {'release_sha256':RELEASE_SHA,'approval_sha256':APPROVAL_SHA,'pilot_sha256':source,'implementation_sha256':pilot.digest(Path(__file__)),'selection':'All 18 existing validation-selected checkpoints, no test-based selection. Primary missing-context model family, genuine and shuffled are controls. Compare all three seeds; report every model.','statistical':{'next':'trigram','restore':'bidirectional'},'jobs':jobs,'test_evaluated':False,'limitations':['Checkpoint hashes recorded after training; original trainer did not store checkpoint digests. Validation replay is required before test scoring.','Internal group-disjoint holdout, not a verified artefact-disjoint external benchmark.']}
    write_json(output,plan)
    return plan


def verify_plan(path):
    plan = read_json(path)
    if plan['release_sha256'] != RELEASE_SHA or plan['approval_sha256'] != APPROVAL_SHA or plan['pilot_sha256'] != pilot.digest(Path(pilot.__file__)) or plan['implementation_sha256'] != pilot.digest(Path(__file__)) or plan['test_evaluated'] is not False:
        raise ValueError('Frozen plan mismatch')
    if {(j['task'],j['seed'],j['mode']) for j in plan['jobs']} != {(t,s,m) for t in TASKS for s in SEEDS for m in MODES} or len(plan['jobs']) != 18:
        raise ValueError('Incomplete checkpoint plan')
    for j in plan['jobs']:
        if pilot.digest(Path(j['checkpoint'])) != j['sha256'] or pilot.digest(Path(j['summary'])) != j['summary_sha256']:
            raise ValueError('Frozen checkpoint or summary changed')
    return plan


def infer(model, examples, device, batch=256, embeddings=False, group_keys=None):
    from collections import defaultdict
    metrics = statistical.Metrics()
    groups = defaultdict(statistical.Metrics)
    position = 0
    if group_keys is not None and len(group_keys)!=len(examples[2]): raise ValueError('Group target count mismatch')
    vectors = []
    dataset = TensorDataset(*(torch.from_numpy(a) for a in examples))
    model.eval()
    with torch.inference_mode():
        for x,c,y in DataLoader(dataset,batch_size=batch):
            x,c,y = x.to(device),c.to(device),y.to(device)
            hidden = model.hidden(x)
            logits = model.head(torch.cat((hidden,model.context(c)),1))
            safe = (y-2).clamp_min(0)
            value = logits.gather(1,safe[:,None])
            index = torch.arange(logits.shape[1],device=device)[None,:]
            ranks = 1+(logits>value).sum(1)+((logits==value)&(index<safe[:,None])).sum(1)
            losses = nn.functional.cross_entropy(logits,safe,reduction='none')
            for target,rank,loss in zip(y.cpu().tolist(),ranks.cpu().tolist(),losses.cpu().tolist()):
                rank,loss = (rank,loss) if target>=2 else (None,None)
                metrics.add(rank,loss)
                if group_keys is not None: groups[group_keys[position]].add(rank,loss)
                position += 1
            if embeddings:
                vectors.append(hidden.cpu().numpy())
    result=metrics.result()
    if group_keys is not None: result.update(macro_metrics(groups))
    return result,np.concatenate(vectors) if embeddings else None


def macro_metrics(groups):
    results=[m.result() for m in groups.values()]
    return {**{f'macro_group_{k}':float(np.mean([r[k] for r in results])) for k in ('top1_all','top5_all','top10_all','mrr_all','coverage')},'groups':len(results)}


def target_groups(rows,task):
    return [r['group'] for r in rows for _ in range(len(r['signs'])-(2 if task=='restore' else 1))]


def load_model(job,vocab,encode,device):
    model = FrozenTransformer(len(vocab)+2,len(encode({})),8*(2 if job['task']=='restore' else 1),128,4).to(device)
    model.load_state_dict(torch.load(job['checkpoint'],map_location=device,weights_only=True),strict=True)
    return model


def replay(job,model,valid,vocab,encode,device):
    result,_ = infer(model,pilot.examples(valid,vocab,encode,8,job['task'],job['mode'],job['seed']+1),device)
    expected = job['validation']
    if result['targets'] != expected['targets'] or result['supported'] != expected['supported'] or abs(result['nll_supported']-expected['nll_supported'])>0.0002 or any(abs(result[k]-expected[k])>0.002 for k in ('top1_all','top5_all','mrr_all')):
        raise ValueError(f'Validation replay differs: {job["task"]}/{job["seed"]}/{job["mode"]}: {result}')
    return result


def pooled(model,rows,vocab,encode,task,device):
    _, vectors = infer(model,pilot.examples(rows,vocab,encode,8,task,'missing',17),device,embeddings=True)
    sizes = [len(r['signs'])-(2 if task=='restore' else 1) for r in rows]
    if sum(sizes)!=len(vectors):
        raise ValueError('Window count mismatch')
    cuts = np.cumsum([0,*sizes])
    return normalize(np.stack([vectors[a:b].mean(0) for a,b in zip(cuts[:-1],cuts[1:])]))


def source_pattern(row):
    aliases = row['candidate_evidence']['source_aliases']
    return tuple(bool(aliases.get(k)) for k in ('EDCS-ID','EDH-ID','trismegistos_uri'))


def neighbourhood(rows,matrices,k=10):
    train=np.array([i for i,r in enumerate(rows) if r['partition']=='train'])
    valid=np.array([i for i,r in enumerate(rows) if r['partition']=='validation'])
    lengths=np.array([len(r['signs']) for r in rows]); ctx=[r['context'] for r in rows]
    start=np.array([c['date_start'] for c in ctx]); end=np.array([c['date_end'] for c in ctx]); widths=end-start
    patterns=[source_pattern(r) for r in rows]
    if {rows[i]['group'] for i in train}&{rows[i]['group'] for i in valid}:
        raise ValueError('Group overlap')
    records=[]
    for metric in ('shared_region','shared_material','date_overlap','date_gap_years'):
        field=metric[7:] if metric.startswith('shared_') else None
        for q in valid:
            if field and not ctx[q].get(field): continue
            eligible=np.array([i for i in train if not field or ctx[i].get(field)],dtype=int)
            matched=np.array([i for i in eligible if patterns[i]==patterns[q] and 2*lengths[q]<=3*lengths[i] and 2*lengths[i]<=3*lengths[q] and abs(widths[i]-widths[q])<=50],dtype=int)
            controls=[('unmatched',eligible),('matched_alias_availability_length_width',matched)]
            if len(matched)>=k: controls.append(('unmatched_on_matched_queries',eligible))
            for control,ref in controls:
                if len(ref)<k: continue
                if field: values=np.array([ctx[i][field]==ctx[q][field] for i in ref],dtype=float)
                elif metric=='date_overlap': values=((start[q]<=end[ref])&(end[q]>=start[ref])).astype(float)
                else: values=np.maximum(0,np.maximum(start[q]-end[ref],start[ref]-end[q])).astype(float)
                for name,matrix in matrices.items():
                    scores=matrix[ref]@matrix[q]
                    order=np.argsort(-scores,kind='stable')[:k]
                    records.append({'representation':name,'control':control,'metric':metric,'id':rows[q]['id'],'group':rows[q]['group'],'reference_pool':len(ref),'observed':float(values[order].mean()),'random_baseline':float(values.mean())})
    return records


def candidate_neighbours(rows,matrices,k=10):
    train=np.array([i for i,r in enumerate(rows) if r['partition']=='train'])
    valid=np.array([i for i,r in enumerate(rows) if r['partition']=='validation'])
    records=[]
    for name in ('linguistic','neural-next-17','neural-restore-17'):
        matrix=matrices[name]
        scores=matrix[valid]@matrix[train].T
        for q,score in zip(valid,scores):
            for rank,j in enumerate(np.argsort(-score,kind='stable')[:k],1):
                records.append({'representation':name,'query_id':rows[q]['id'],'reference_id':rows[train[j]]['id'],'rank':rank,'cosine':float(score[j])})
    return records


def aggregate(records):
    from collections import defaultdict
    grouped=defaultdict(list)
    for row in records: grouped[(row['representation'],row['control'],row['metric'])].append(row)
    result=[]
    for (rep,control,metric),subset in sorted(grouped.items()):
        groups=defaultdict(list)
        for r in subset: groups[r['group']].append(r['observed']-r['random_baseline'])
        sums=np.array([sum(v) for v in groups.values()]); counts=np.array([len(v) for v in groups.values()]); rng=np.random.default_rng(17)
        sample=rng.integers(0,len(groups),size=(10000,len(groups)))
        boot=sums[sample].sum(1)/counts[sample].sum(1)
        result.append({'representation':rep,'control':control,'metric':metric,'queries':len(subset),'groups':len(groups),'observed':float(np.mean([r['observed'] for r in subset])),'random_baseline':float(np.mean([r['random_baseline'] for r in subset])),'difference':float(sums.sum()/counts.sum()),'ci_lower':float(np.quantile(boot,.025)),'ci_upper':float(np.quantile(boot,.975))})
    return result


def run(release,approval,plan_path,output,device,holdout=False):
    if output.exists(): raise FileExistsError(output)
    rows=checked_release(release,approval); plan=verify_plan(plan_path); plan_sha=pilot.digest(plan_path)
    train=[r for r in rows if r['partition']=='train']; valid=[r for r in rows if r['partition']=='validation']; vocab=pilot.vocabulary(train); encode,_=pilot.context_encoder(train)
    torch.set_num_threads(2)
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    output.mkdir(parents=True,exist_ok=False)
    validation=[]
    dev,matrices=representations(rows,17) if not holdout else ([],{})
    for job in plan['jobs']:
        model=load_model(job,vocab,encode,device)
        validation.append({'task':job['task'],'seed':job['seed'],'mode':job['mode'],**replay(job,model,valid,vocab,encode,device)})
        if not holdout and job['mode']=='missing':
            name=f'neural-{job["task"]}-{job["seed"]}'
            matrices[name]=pooled(model,dev,vocab,encode,job['task'],device)
        print('Replayed',job['task'],job['seed'],job['mode'],flush=True)
    write_csv(output/'validation-replay.csv',validation)
    if holdout:
        from collections import defaultdict
        test=[r for r in rows if r['partition']=='test']; results=[]
        for task in TASKS:
            mode=plan['statistical'][task]
            model=statistical.BackoffModel(mode,len(vocab)).fit(statistical.targets(train,vocab,task)); metric=statistical.Metrics()
            groups=defaultdict(statistical.Metrics)
            for group,left,right,target in statistical.targets(test,vocab,task):
                rank,loss=model.predict_rank(left,right,target); metric.add(rank,loss); groups[group].add(rank,loss)
            results.append({'task':task,'seed':0,'mode':mode,**metric.result(),**macro_metrics(groups)})
        for job in plan['jobs']:
            model=load_model(job,vocab,encode,device)
            metric,_=infer(model,pilot.examples(test,vocab,encode,8,job['task'],job['mode'],job['seed']+1),device,group_keys=target_groups(test,job['task']))
            results.append({'task':job['task'],'seed':job['seed'],'mode':job['mode'],**metric})
        write_csv(output/'test-results.csv',results)
        summary=[]
        for task in TASKS:
            for mode in (plan['statistical'][task],*MODES):
                subset=[r for r in results if r['task']==task and r['mode']==mode]
                for metric in ('top1_all','top5_all','top10_all','mrr_all','perplexity_supported','macro_group_top1_all','macro_group_mrr_all'):
                    vals=[r[metric] for r in subset if r[metric] is not None]
                    summary.append({'task':task,'mode':mode,'metric':metric,'mean':float(np.mean(vals)) if vals else None,'sample_std':float(np.std(vals,ddof=1)) if len(vals)>1 else None,'runs':len(vals)})
        write_csv(output/'test-summary.csv',summary)
    else:
        records=neighbourhood(dev,matrices); write_csv(output/'per-query.csv',records); write_csv(output/'neighbourhood.csv',aggregate(records))
        write_csv(output/'rows.csv',[{'id':r['id'],'partition':r['partition'],'group':r['group'],'region':r['context'].get('region'),'material':r['context'].get('material'),'date_start':r['context']['date_start'],'date_end':r['context']['date_end'],'length':len(r['signs'])} for r in dev])
        np.savez_compressed(output/'vectors.npz',**matrices)
        write_csv(output/'candidate-neighbours.csv',candidate_neighbours(dev,matrices))
        with (output/'development-observations.jsonl').open('x',encoding='utf-8') as f:
            for row in dev: f.write(json.dumps(row,allow_nan=False)+'\n')
    verify_plan(plan_path)
    if pilot.digest(plan_path)!=plan_sha: raise ValueError('Plan changed')
    report={'plan_sha256':plan_sha,'release_sha256':RELEASE_SHA,'approval_sha256':APPROVAL_SHA,'implementation_sha256':pilot.digest(Path(__file__)),'test_evaluated':holdout,'device':device,'limitations':['Matched availability pattern is a proxy, not institution identity. Length ratio at most 1.5, interval width difference at most 50 years. Queries with fewer than ten eligible references omitted; unmatched_on_matched_queries uses the identical query subset.','Neural embeddings average hidden states of original prediction windows, not a jointly trained inscription encoder.','Controls are exploratory; remaining confounding and shared training-reference dependence persist.','Holdout is internal and must not be used to tune subsequent models.'],'output_sha256':{p.name:pilot.digest(p) for p in output.iterdir() if p.is_file()}}
    write_json(output/'summary.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=('freeze','development','holdout'))
    for name in ('release','approval','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--neural',type=Path); p.add_argument('--plan',type=Path); p.add_argument('--device',choices=('cpu','cuda'),default='cpu'); p.add_argument('--confirm-holdout',action='store_true')
    a=p.parse_args()
    if a.action=='freeze':
        if not a.neural: p.error('--neural required')
        result=freeze(a.release,a.approval,a.neural,a.output)
    else:
        if not a.plan or (a.action=='holdout' and not a.confirm_holdout): p.error('Plan and explicit holdout confirmation required')
        if a.device=='cuda':
            from pictoglyphml.training.runtime.devices import discover,select_devices,exclusive_session
            import os
            root=Path(os.environ['PICTOGLYPH_RESEARCH_ROOT']); devices=select_devices(['0'],discover())
            with exclusive_session(root,Path.cwd(),devices,legacy_aliases=(Path('/mnt/i/PictoGlyph/research/experiments/eligible-embeddings.lock'),)): result=run(a.release,a.approval,a.plan,a.output,a.device,a.action=='holdout')
        else: result=run(a.release,a.approval,a.plan,a.output,a.device,a.action=='holdout')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
