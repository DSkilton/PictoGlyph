"""Frozen retrieval explanations for PictoGlyph: development validation only."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import pg_research_common as c
from . import pg_multiple_prototypes as p
from . import pg_augmentation_training as t
from .pg_observation_learning import ModalityFusionEncoder


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path.name}')
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def load_model(data, path):
    checkpoint = torch.load(path, map_location=data.device, weights_only=True)
    expected = {'mode': 'gated', 'classes': data.classes, 'image_dim': data.x.shape[1], 'metadata_dim': data.m.shape[1], 'neighbour_dim': 0}
    if any(checkpoint.get(k) != v for k, v in expected.items()):
        raise ValueError('Fused checkpoint architecture or class mismatch')
    model = ModalityFusionEncoder(checkpoint['image_dim'], checkpoint['metadata_dim'], 0, len(data.classes), 'gated', checkpoint['dimension']).to(data.device)
    model.load_state_dict(checkpoint['model']); model.eval(); model.requires_grad_(False)
    return model


@torch.no_grad()
def encode(model, x, m, batch_size):
    parts = []
    for xi, mi in zip(x.split(batch_size), m.split(batch_size)):
        result = t.forward(model, xi, mi, mi.ne(0).any(1))
        parts.append(result['combined'])
    z = torch.cat(parts)
    if not torch.isfinite(z).all() or not torch.allclose(z.norm(dim=1), torch.ones(len(z), device=z.device), atol=2e-5):
        raise ValueError('Invalid encoded vector')
    return F.normalize(z, dim=1)


def ranks(scores, targets):
    valid = targets >= 0
    true = scores.gather(1, targets.clamp_min(0)[:, None]).squeeze(1)
    rank = (scores >= true[:, None]-1e-7).sum(1)
    return torch.where(valid, rank, 0)


def fixed_rivals(scores, targets):
    other = scores.clone()
    other.scatter_(1, targets.clamp_min(0)[:, None], -torch.inf)
    return other.argmax(1)


def shapley_two(empty, image, metadata, full):
    return .5*(image-empty+full-metadata), .5*(metadata-empty+full-image)


@torch.no_grad()
def modality_shap(model, x, m, full_z, contrast, background_x, background_m, batch_size):
    base_z = encode(model, background_x, background_m, batch_size).mean(0)
    empty = contrast @ base_z
    full = (full_z*contrast).sum(1)
    image_only = torch.zeros_like(full); metadata_only = torch.zeros_like(full)
    for bx, bm in zip(background_x, background_m):
        image_only += (encode(model, x, bm.expand(len(x), -1), batch_size)*contrast).sum(1)
        metadata_only += (encode(model, bx.expand(len(x), -1), m, batch_size)*contrast).sum(1)
    image_only /= len(background_x); metadata_only /= len(background_x)
    phi_x, phi_m = shapley_two(empty, image_only, metadata_only, full)
    residual = full-empty-phi_x-phi_m
    if float(residual.abs().max()) > 2e-6:
        raise ValueError('Shapley additivity failure')
    return {'background_margin': empty, 'image_coalition': image_only, 'metadata_coalition': metadata_only, 'full_margin': full, 'image_shap': phi_x, 'metadata_shap': phi_m, 'interaction': full-image_only-metadata_only+empty, 'residual': residual}, base_z


def bucket(n):
    return '0 (unsupported)' if n == 0 else '1–4' if n < 5 else '5–19' if n < 20 else '20–99' if n < 100 else '100+'


def metrics_by_frequency(data, scores, baseline, seed, gallery, arm, counts):
    target = data.y[data.n:]; rr = ranks(scores, target).cpu().numpy(); before = ranks(baseline, target).cpu().numpy()
    labels = np.asarray(data.labels[data.n:]); buckets = np.array([bucket(counts[x]) for x in labels]); rows = []
    for b in ['all', *sorted(set(buckets))]:
        ids = np.arange(len(rr)) if b == 'all' else np.flatnonzero(buckets == b)
        r, old = rr[ids], before[ids]; lab = labels[ids]; valid = r>0
        rows.append(dict(seed=seed, gallery=gallery, intervention=arm, bucket=b, queries=len(ids), classes=len(set(lab)), top_1=float((r==1).mean()), top_5=float((valid&(r<=5)).mean()), top_10=float((valid&(r<=10)).mean()), mrr=float(np.mean(1/np.where(valid,r,np.inf))), macro_top_1=float(np.mean([(r[lab==x]==1).mean() for x in set(lab)])), corrected=int(((old!=1)&(r==1)).sum()), harmed=int(((old==1)&(r!=1)).sum()), rank_improved=int(((r<old)&valid).sum()), rank_worsened=int(((r>old)&valid).sum())))
    return rows


def leave_one_out(query, member_vectors):
    if len(member_vectors) <= 1:
        return None
    total = member_vectors.sum(0); remainder = total[None,:]-member_vectors
    valid = remainder.norm(dim=1)>1e-8
    full = query @ F.normalize(total, dim=0)
    removed = F.normalize(remainder, dim=1) @ query
    return [float(full-v) if ok else None for v,ok in zip(removed,valid)]


def signatures(data):
    unique = torch.unique(data.m[:data.n], dim=0)
    result = []
    for v in unique:
        if not v.ne(0).any(): continue
        matches = torch.nonzero((data.m[:data.n]==v).all(1), as_tuple=True)[0]
        first = data.rows[int(matches[0])]
        label = '|'.join(f'{k}={first.get(k, "")}' for k in data.info['metadata_vocabulary'])
        result.append((label,v))
    return result


def mean_summary(rows):
    groups = defaultdict(list)
    for r in rows: groups[r['gallery'],r['intervention'],r['bucket']].append(r)
    result = []
    for (gallery,arm,b), items in sorted(groups.items()):
        row = dict(gallery=gallery, intervention=arm, bucket=b, seeds=len(items), queries=items[0]['queries'], classes=items[0]['classes'])
        for key in (*t.METRICS, 'corrected','harmed','rank_improved','rank_worsened'):
            row[key] = float(np.mean([i[key] for i in items]))
        row['mrr_std'] = float(np.std([i['mrr'] for i in items]))
        result.append(row)
    return result


def write_viewer(folder, details, transitions, loo):
    by_row=defaultdict(list); references=defaultdict(list)
    for r in transitions: by_row[r['row']].append(r)
    for r in loo: references[r['query_row']].append(r)
    payload=[dict(r, interventions=by_row[r['row']], references=references[r['row']]) for r in details]
    safe=json.dumps(payload, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    (folder/'index.html').write_text(VIEWER.replace('__DATA__',safe),encoding='utf-8')


VIEWER = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PictoGlyph · Retrieval explanations</title><style>
*{box-sizing:border-box}body{margin:0;background:#f2f1ed;color:#263d43;font:15px system-ui,sans-serif}header{background:#263d43;color:white;padding:22px}h1{font-size:24px;margin:0}main{max-width:1250px;margin:auto;padding:18px;display:grid;gap:14px}section{background:white;border:1px solid #d5dad5;border-radius:8px;padding:16px}h2{font-size:18px;margin:0 0 12px}label{display:inline-grid;gap:5px;margin:0 12px 10px 0}select{max-width:95vw;padding:8px;font:inherit}p{line-height:1.5}table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}td{overflow-wrap:anywhere}small{color:#59686b}.bar{display:grid;grid-template-columns:130px 1fr 75px;gap:8px;align-items:center;margin:10px 0}.track{height:20px;background:#f0f1ee;position:relative}.track:before{content:'';position:absolute;left:50%;height:100%;border-left:1px solid #888}.fill{height:100%;position:absolute}.scroll{overflow:auto}a{color:#326d77}
</style><header><h1>PictoGlyph · Retrieval explanations</h1><p>Frozen multimodal model · development validation only</p></header><main><section><label>Symbol<select id="symbol"></select></label><label>Query<select id="query"></select></label><label>Filter<select id="filter"><option value="all">All queries</option><option value="wrong">Incorrect only</option><option value="negative">Negative metadata SHAP</option></select></label><p id="identity"></p><small>Fixed rival: strongest incorrect candidate under the unmodified model. Positive margins favour the true symbol. Source records remain unchanged.</small></section><section><h2>Modality contributions</h2><div id="bars"></div><p id="base"></p><small>Exact two-group interventional Shapley values for a finite reference background. Not causal or pixel-level explanations.</small></section><section class="scroll"><h2>Metadata interventions</h2><table id="interventions"></table></section><section class="scroll"><h2>Reference evidence · leave one out</h2><p>Positive margin contribution means the reference member increases the true-versus-rival margin. Contributions are not additive.</p><table id="refs"></table></section><section><a href="query_interventions.csv">Query interventions CSV</a> · <a href="modality_shap.csv">Modality SHAP CSV</a> · <a href="../../frequency_summary.csv">Across-seed frequency summary</a></section></main><script type="application/json" id="data">__DATA__</script><script>
const D=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id), el=(tag,text)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e}, num=x=>x==null?'undefined':Number(x).toFixed(4);
function opts(id,items){$(id).replaceChildren(...items.map(([v,t])=>{const o=el('option',t);o.value=v;return o}))}
function table(id,headers,rows){const t=$(id);t.replaceChildren();const head=el('tr');headers.forEach(h=>head.append(el('th',h)));t.append(head);rows.forEach(r=>{const tr=el('tr');r.forEach(v=>tr.append(el('td',v)));t.append(tr)})}
function filtered(){return D.filter(r=>$('filter').value==='all'||($('filter').value==='wrong'?r.rank!==1:r.metadata_shap< -1e-7))}
function symbols(){const list=[...new Set(filtered().map(r=>r.symbol))].sort();opts('symbol',list.map(x=>[x,x]));queries()}
function queries(){const list=filtered().filter(r=>r.symbol===$('symbol').value);opts('query',list.map(r=>[r.row,`#${r.row} · rank ${r.rank} · ${r.style||'missing style'}`]));show()}
function show(){const r=D.find(r=>String(r.row)===$('query').value);if(!r){$('identity').textContent='No matching queries';$('bars').replaceChildren();$('base').textContent='';$('interventions').replaceChildren();$('refs').replaceChildren();return}$('identity').textContent=`${r.symbol} · query ${r.row} · rank ${r.rank} · rival ${r.rival} · style ${r.style||'missing'} · ${r.reference_count} reference occurrences · SHA-256 ${r.sha256}`;
const scale=Math.max(Math.abs(r.image_shap),Math.abs(r.metadata_shap),1e-9);$('bars').replaceChildren();for(const [name,v] of [['Image',r.image_shap],['Metadata',r.metadata_shap]]){const line=el('div');line.className='bar';const track=el('div');track.className='track';const fill=el('div');fill.className='fill';const w=Math.abs(v)/scale*50;fill.style.width=w+'%';fill.style.left=(v<0?50-w:50)+'%';fill.style.background=v<0?'#b56565':'#346b74';track.append(fill);line.append(el('span',name),track,el('span',num(v)));$('bars').append(line)}$('base').textContent=`Background margin ${num(r.background_margin)} + image ${num(r.image_shap)} + metadata ${num(r.metadata_shap)} = full margin ${num(r.full_margin)}. Interaction: ${num(r.interaction)}.`;
table('interventions',['Intervention','Rank','Prediction','Fixed margin'],r.interventions.map(t=>[t.intervention,t.rank,t.predicted,num(t.fixed_margin)]));table('refs',['Candidate','Role','Reference row','Style','Margin contribution','Source component'],r.references.slice().sort((a,b)=>Math.abs(b.margin_contribution||0)-Math.abs(a.margin_contribution||0)).map(t=>[t.candidate,t.role,t.reference_row,t.style,num(t.margin_contribution),t.document_component]))}
$('filter').onchange=symbols;$('symbol').onchange=queries;$('query').onchange=show;symbols();
</script></html>'''


@torch.no_grad()
def run(data,args):
    if args.support<1 or args.background<1 or args.batch_size<1 or not args.seeds or min(args.seeds)<0 or len(set(args.seeds))!=len(args.seeds):
        raise ValueError('Invalid settings')
    supports, matrices, previous, hashes = p.verify_inputs(data,args.training,args.seeds,[args.support])
    config = json.loads((args.training/'configuration.json').read_text())
    common = [i for i,s in enumerate(data.classes) if s in config['common_cohort_classes']]
    galleries = args.galleries
    views = None
    if 'pooled_gallery' in galleries:
        if args.augmentation is None: raise ValueError('Pooled gallery requires --augmentation')
        views = t.CachedViews(data,args.augmentation)
        if views.hashes != config['augmentation_input_sha256']: raise ValueError('Augmentation hashes differ from training')
    args.output.mkdir(parents=True,exist_ok=False)
    labels = data.labels; counts = Counter(labels[:data.n]); y = data.y[data.n:]; valid = y>=0; safe = y.clamp_min(0)
    if not valid.any(): raise ValueError('No supported validation queries for attribution')
    xq,mq = data.x[data.n:],data.m[data.n:]; options = signatures(data)
    background_ids = np.random.default_rng(args.background_seed).choice(data.n,min(data.n,args.background),replace=False).tolist()
    c.write_json(args.output/'background.json',[{'row':i,'sha256':data.rows[i]['sha256'],'document_component':data.rows[i]['document_component']} for i in background_ids])
    all_metrics=[]; shap_summary=[]; baseline_checks=[]
    for seed in args.seeds:
        checkpoint=args.training/f'seed-{seed}'/'fused_consistency'/'model.pt'
        hashes[str(checkpoint.relative_to(args.training))]=c.sha(checkpoint)
        model=load_model(data,checkpoint)
        groups=[(label,None,supports[seed][label][:args.support]) for label in range(len(data.classes))]
        bx,bm=data.x[data.subset(background_ids)],data.m[data.subset(background_ids)]
        for gallery in galleries:
            folder=args.output/f'seed-{seed}'/gallery; folder.mkdir(parents=True)
            matrix=data.x if gallery=='original_gallery' else views.pooled
            z=encode(model,matrix,data.m,args.batch_size)
            saved=torch.as_tensor(matrices[seed,'fused',gallery],device=data.device)
            if not torch.allclose(z,saved,atol=2e-5,rtol=2e-5): raise ValueError('Checkpoint does not reproduce saved fused vectors')
            baseline,proto=p.score_groups(data,saved,groups)
            saved_query=F.normalize(saved[data.n:],dim=1)
            p.verify_baseline(p.evaluate(data,baseline,common),previous,seed,'fused',gallery,args.support)
            vs=torch.as_tensor(matrices[seed,'visual',gallery],device=data.device)
            visual_scores,_=p.score_groups(data,vs,groups)
            p.verify_baseline(p.evaluate(data,visual_scores,common),previous,seed,'visual',gallery,args.support)
            baseline_checks.append({'seed':seed,'gallery':gallery,'saved_vectors_match':True,'both_baselines_reproduced':True})
            removed=encode(model,matrix,torch.zeros_like(data.m),args.batch_size)
            query_missing=removed[data.n:]@proto.T
            _,ref_missing_proto=p.score_groups(data,removed,groups)
            scores={'fused_full':baseline,'independent_visual':visual_scores,'query_metadata_removed':query_missing,'reference_metadata_removed':saved_query@ref_missing_proto.T,'both_metadata_removed':removed[data.n:]@ref_missing_proto.T}
            for name,signature in options:
                scores['query_substitute:'+name]=encode(model,xq,signature.expand_as(mq),args.batch_size)@proto.T
            base_rank=ranks(baseline,y); rival=fixed_rivals(baseline,y); contrast=proto[safe]-proto[rival]
            explanations,base_z=modality_shap(model,xq,mq,saved_query,contrast,bx,bm,args.batch_size)
            latent=(saved_query-base_z)*contrast
            if not torch.allclose(explanations['full_margin'][valid], (baseline[torch.arange(len(y),device=data.device),safe]-baseline[torch.arange(len(y),device=data.device),rival])[valid],atol=2e-6): raise ValueError('Explained margin differs from baseline retrieval')
            if not torch.allclose(latent.sum(1),explanations['full_margin']-explanations['background_margin'],atol=2e-6): raise ValueError('Latent additive contribution mismatch')
            np.savez_compressed(folder/'latent_contributions.npz',rows=np.arange(data.n,len(data.rows))[valid.cpu().numpy()],contributions=latent[valid].cpu().numpy(),background_mean=base_z.cpu().numpy())
            details=[]; transitions=[]; loo=[]
            saved_cpu=saved.cpu(); query_cpu=saved_query.cpu(); base_rank_cpu=base_rank.cpu(); rival_cpu=rival.cpu(); safe_cpu=safe.cpu(); valid_cpu=valid.cpu(); metadata_present=mq.ne(0).any(1).cpu(); explanation_cpu={k:v.cpu() for k,v in explanations.items()}
            for arm,s in scores.items():
                all_metrics.extend(metrics_by_frequency(data,s,baseline,seed,gallery,arm,counts))
                rr=ranks(s,y).cpu(); pred=s.argmax(1).cpu(); ties=(s>=s.max(1).values[:,None]-1e-7).sum(1).cpu(); s=s.cpu()
                for j in range(len(xq)):
                    i=data.n+j; label=labels[i]; supported=bool(valid_cpu[j]); target=int(safe_cpu[j]); competitor=int(rival_cpu[j]); rank=int(rr[j])
                    transitions.append(dict(row=i,sha256=data.rows[i]['sha256'],document_component=data.rows[i]['document_component'],symbol=label,style=data.rows[i].get('style',''),reference_count=counts[label],intervention=arm,baseline_rank=int(base_rank_cpu[j]),rank=rank,predicted=data.classes[int(pred[j])] if int(ties[j])==1 else '(tied best)',true_score=float(s[j,target]) if supported else None,fixed_rival=data.classes[competitor] if supported else None,fixed_margin=float(s[j,target]-s[j,competitor]) if supported else None))
            for j in torch.nonzero(valid_cpu,as_tuple=True)[0].tolist():
                i=data.n+j; target=int(safe_cpu[j]); competitor=int(rival_cpu[j]); row=data.rows[i]; label=labels[i]
                values={k:float(v[j]) for k,v in explanation_cpu.items()}
                details.append(dict(row=i,sha256=row['sha256'],symbol=label,style=row.get('style',''),metadata_present=bool(metadata_present[j]),reference_count=counts[label],rank=int(base_rank_cpu[j]),rival=data.classes[competitor],**values))
                for cls,sign in [(target,1),(competitor,-1)]:
                    members=groups[cls][2]; delta=leave_one_out(query_cpu[j],saved_cpu[members])
                    if delta is None: continue
                    for k,d in zip(members,delta):
                        loo.append(dict(query_row=i,query_sha256=row['sha256'],true_symbol=label,candidate=data.classes[cls],role='true' if sign==1 else 'rival',reference_row=k,reference_sha256=data.rows[k]['sha256'],document_component=data.rows[k]['document_component'],style=data.rows[k].get('style',''),support=len(members),score_contribution=d,margin_contribution=None if d is None else sign*d))
            write_csv(folder/'query_interventions.csv',transitions); write_csv(folder/'modality_shap.csv',details)
            if loo: write_csv(folder/'reference_leave_one_out.csv',loo)
            write_viewer(folder,details,transitions,loo)
            for b in ['all',*sorted({bucket(r['reference_count']) for r in details})]:
                items=[r for r in details if b=='all' or bucket(r['reference_count'])==b]
                for presence in ['all','present','missing']:
                    sub=[r for r in items if presence=='all' or r['metadata_present']==(presence=='present')]
                    if sub:
                        vals=np.array([r['metadata_shap'] for r in sub]); shap_summary.append(dict(seed=seed,gallery=gallery,bucket=b,metadata=presence,queries=len(sub),mean_image_shap=float(np.mean([r['image_shap'] for r in sub])),mean_metadata_shap=float(vals.mean()),mean_abs_metadata_shap=float(np.abs(vals).mean()),metadata_positive_fraction=float((vals>1e-7).mean()),metadata_negative_fraction=float((vals< -1e-7).mean())))
            print(f'{seed} {gallery}: baseline MRR={p.evaluate(data,baseline,common)["all_classes"]["mrr"]:.4f}, {len(details)} explained queries, {len(loo)} reference contributions',flush=True)
    write_csv(args.output/'frequency_per_seed.csv',all_metrics); write_csv(args.output/'frequency_summary.csv',mean_summary(all_metrics)); write_csv(args.output/'shap_summary.csv',shap_summary)
    c.write_json(args.output/'configuration.json',dict(status='DEVELOPMENT_VALIDATION_ONLY',cache=data.info,input_sha256=hashes,implementation_sha256=c.sha(__file__),seeds=args.seeds,galleries=galleries,support=args.support,background_seed=args.background_seed,background_rows=background_ids,background_definition='uniform sample of original reference parents; same paired background across seeds; empirical interventional two-group Shapley, not conditional or causal',target='correct symbol cosine score minus strongest incorrect symbol under full fused retrieval; rival fixed per query, gallery and seed; unsupported queries excluded from attributions',interventions='metadata removed or substituted in frozen model, original query images unchanged; all observed reference signatures substituted even if counterfactual is historically implausible; no source metadata changed',latent='exact additive contributions of normalised fused coordinates to fixed linear cosine margin relative to mean background encoding; basis dependent, not pixel or semantic attribution',reference='full candidate score minus score after removing one constituent and renormalising its prototype; signed toward true-minus-rival margin; singleton or degenerate removals not defined; not causal evidence or historical confidence',baseline_checks=baseline_checks,augmentation_sha256=None if views is None else views.hashes,limitations=['Development validation only; no final test vectors.', 'Writing style is the available context, not historical ground truth.', 'Background replacement can create implausible image/metadata combinations.', 'Seed averages share the same queries; not independent test sets.', 'Metadata ablation on one or both sides is a frozen-model intervention, not a retrained baseline.']))
    print('Explainability summary:',args.output/'frequency_summary.csv',flush=True)
    return all_metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','training','output'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--augmentation',type=Path); parser.add_argument('--device',default='auto'); parser.add_argument('--seeds',type=int,nargs='+',default=[17,42,73]); parser.add_argument('--support',type=int,default=10); parser.add_argument('--background',type=int,default=32); parser.add_argument('--background-seed',type=int,default=2026); parser.add_argument('--batch-size',type=int,default=256); parser.add_argument('--galleries',nargs='+',choices=p.GALLERIES,default=['original_gallery'])
    args=parser.parse_args(); args.dataset=None; args.galleries=list(dict.fromkeys(args.galleries)); run(c.load(args),args)


if __name__=='__main__': main()
