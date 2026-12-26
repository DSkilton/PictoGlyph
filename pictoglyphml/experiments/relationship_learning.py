"""Bounded MMM development experiment: identity geometry and explicit style relationships."""
from __future__ import annotations

from pictoglyphml.analysis.umap_policy import legacy_umap

import argparse
import csv
import html
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import augmentation_training as t
from . import image_augmentation as a
from . import multiple_prototypes as p
from . import research_common as c
from . import symbol_sets as h
from .observation_learning import ModalityFusionEncoder

ARMS = ('matched_visual', 'matched_fused', 'contrastive_visual', 'contrastive_fused', 'relationship', 'shuffled_relationship')


def style_targets(data):
    vocab = data.info['metadata_vocabulary'].get('style', [])
    if len(vocab) < 2 or data.info['metadata_vocabulary'] != {'style': vocab}:
        raise ValueError('This bounded experiment requires style-only metadata with at least two reference styles')
    if data.m.shape[1] != len(vocab) or not torch.all((data.m == 0) | (data.m == 1)) or (data.m.sum(1) > 1).any():
        raise ValueError('Expected reference-fitted one-hot style metadata')
    y = data.m.argmax(1).masked_fill(data.m.sum(1) == 0, -1)
    if len(torch.unique(y[:data.n][y[:data.n] >= 0])) != len(vocab):
        raise ValueError('Reference style vocabulary mismatch')
    return y


def shuffled_targets(y, n, seed):
    result = y.clone()
    ids = torch.where(y[:n] >= 0)[0]
    order = torch.as_tensor(np.random.default_rng(seed + 991).permutation(len(ids)), device=y.device)
    result[ids] = y[ids[order]]
    return result


def contrastive(z, labels, documents, temperature=.1):
    if temperature <= 0:
        raise ValueError('Temperature must be positive')
    same = labels[:, None] == labels[None, :]
    distinct = documents[:, None] != documents[None, :]
    diagonal = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positive = same & distinct & ~diagonal
    allowed = (~same | positive) & ~diagonal
    valid = positive.any(1)
    if not valid.any():
        return z.sum() * 0, 0
    scores = (z @ z.T / temperature)[valid]
    mask, pos = allowed[valid], positive[valid]
    log_denominator = torch.logsumexp(scores.masked_fill(~mask, -torch.inf), dim=1)
    mean_positive = (scores * pos).sum(1) / pos.sum(1)
    return (log_denominator - mean_positive).mean(), int(valid.sum())


class RelationshipModel(nn.Module):
    def __init__(self, data, dimension, fused, relationship):
        super().__init__()
        self.encoder = ModalityFusionEncoder(data.x.shape[1], data.m.shape[1], 0, len(data.classes), 'gated' if fused else 'visual', dimension)
        self.style_projection = ModalityFusionEncoder.projector(dimension, dimension) if relationship else None
        self.style_prototypes = nn.Linear(dimension, data.m.shape[1], bias=False) if relationship else None

    def forward(self, x, m, present):
        result = t.forward(self.encoder, x, m, present)
        if self.style_projection is not None:
            z = F.normalize(self.style_projection(result['visual']), dim=1)
            result.update(style=z, style_logits=10 * z @ F.normalize(self.style_prototypes.weight, dim=1).T)
        return result


def train(data, views, args, seed, arm, target_style, documents, folder):
    c.seed_all(seed)
    fused = arm not in ('matched_visual', 'contrastive_visual')
    relational = arm in ('relationship', 'shuffled_relationship')
    use_contrast = arm.startswith('contrastive') or relational
    model = RelationshipModel(data, args.dimension, fused, relational).to(data.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    weights = torch.bincount(data.y[:data.n], minlength=len(data.classes)).float().rsqrt()
    style_weights = torch.bincount(target_style[:data.n][target_style[:data.n] >= 0], minlength=data.m.shape[1]).float().clamp_min(1).rsqrt()
    rng, vrng, drng = (np.random.default_rng(seed + i) for i in (0, 30000, 60000))
    history = []
    for epoch in range(args.epochs):
        model.train(); values = []; anchors = 0; observed = 0
        order = rng.permutation(data.n)
        for start in range(0, data.n, args.batch_size):
            rows = order[start:start + args.batch_size]; ids = data.subset(rows)
            x, m, y = data.x[ids], data.m[ids], data.y[ids]
            x2, changed = views.sample(data, rows, vrng)
            present = m.ne(0).any(1) & torch.as_tensor(drng.random(len(ids)) >= .15, device=data.device)
            left, right = model(x, m, present), model(x2, m, present)
            ce = (t.supervised_loss(left, y, weights, present, fused) + t.supervised_loss(right, y, weights, present, fused)) / 2
            consistency = (1 - F.cosine_similarity(left['combined'][changed], right['combined'][changed], dim=1)).mean() if changed.any() else ce.new_zeros(())
            cl = ce.new_zeros(()); rel = ce.new_zeros(())
            if use_contrast:
                cl, count = contrastive(torch.cat((left['combined'], right['combined'])), y.repeat(2), documents[ids].repeat(2))
                anchors += count
            if relational:
                sy = target_style[ids]; known = sy >= 0
                if known.any():
                    rel = (F.cross_entropy(left['style_logits'][known], sy[known], weight=style_weights) + F.cross_entropy(right['style_logits'][known], sy[known], weight=style_weights)) / 2
                    observed += int(known.sum())
            loss = ce + .5 * consistency + args.contrast_weight * cl + args.relationship_weight * rel
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            values.append([float(v.detach()) for v in (loss, ce, consistency, cl, rel)])
        history.append(dict(epoch=epoch+1, **dict(zip(('loss','identity','consistency','contrastive','relationship'), np.mean(values, axis=0).tolist())), contrastive_anchors=anchors, relationship_rows=observed))
        if epoch == 0 or (epoch+1) % 10 == 0 or epoch+1 == args.epochs:
            print(f'{seed} {arm} epoch {epoch+1}: loss={history[-1]["loss"]:.4f}, cross-document anchors={anchors}, style rows={observed}', flush=True)
    folder.mkdir()
    c.save(folder/'model.pt', {'model': model.state_dict(), 'arm': arm, 'dimension': args.dimension, 'classes': data.classes, 'styles': data.info['metadata_vocabulary']['style'], 'image_dimension': data.x.shape[1]})
    c.write_json(folder/'training.json', {'history': history, 'reference_only': True, 'parent_draws': args.epochs*data.n, 'updates': args.epochs*((data.n+args.batch_size-1)//args.batch_size)})
    return model.eval()


@torch.no_grad()
def encode(model, data, matrix, batch):
    result = {}
    for start in range(0, len(matrix), batch):
        m = data.m[start:start+batch]
        part = model(matrix[start:start+batch], m, m.ne(0).any(1))
        for key in ('combined','visual','style','style_logits','gate'):
            if key in part:
                result.setdefault(key, []).append(part[key])
    return {k: torch.cat(v) for k,v in result.items()}


def geometry(z, labels, n, batch=128):
    z = F.normalize(z, dim=1)
    ref_ids = torch.where(labels[:n] >= 0)[0]; query_ids = torch.where(labels[n:] >= 0)[0] + n
    if not len(ref_ids) or not len(query_ids):
        return None
    sums = [0.,0.]; counts = [0,0]; purity = []; eligible = 0
    ref = z[ref_ids]; ry = labels[ref_ids]
    for ids in query_ids.split(batch):
        sim = (z[ids] @ ref.T).clamp(-1,1); same = labels[ids,None] == ry[None,:]
        for j, mask in enumerate((same, ~same)):
            sums[j] += float((1-sim)[mask].double().sum()); counts[j] += int(mask.sum())
        supported = same.any(1)
        if supported.any():
            idx = sim.topk(min(5,len(ref_ids)), dim=1).indices
            purity.extend((ry[idx] == labels[ids,None]).float().mean(1)[supported].cpu().tolist()); eligible += int(supported.sum())
    distances = [s/k if k else None for s,k in zip(sums,counts)]
    return {'same_distance':distances[0], 'different_distance':distances[1], 'distance_gap':distances[1]-distances[0] if all(v is not None for v in distances) else None, 'same_pairs':counts[0], 'different_pairs':counts[1], 'neighbour_purity_at_5':float(np.mean(purity)) if purity else None,'supported_queries':eligible,'known_queries':len(query_ids)}


def style_probe(z, labels, n, styles):
    x = z[:n][labels[:n]>=0].double(); y = labels[:n][labels[:n]>=0]
    val = z[n:][labels[n:]>=0].double(); truth = labels[n:][labels[n:]>=0]
    if not len(val): return None
    # Fixed reference-only ridge probe; class-balanced weights, intercept unpenalised.
    x = torch.cat((x, torch.ones_like(x[:,:1])),1); val = torch.cat((val, torch.ones_like(val[:,:1])),1)
    w = torch.bincount(y,minlength=styles).double().clamp_min(1).reciprocal()[y]; w = w/w.mean()
    reg = torch.eye(x.shape[1],device=x.device,dtype=x.dtype)*.1; reg[-1,-1] = 0
    coef = torch.linalg.solve(x.T@(x*w[:,None])+reg, x.T@(F.one_hot(y,styles).double()*w[:,None]))
    return style_metrics(val@coef,truth)


def style_metrics(scores, truth):
    if not len(truth): return None
    pred = scores.argmax(1); correct = pred == truth
    true_score = scores.gather(1,truth[:,None]).squeeze(1)
    wrong = scores.masked_fill(F.one_hot(truth,scores.shape[1]).bool(),-torch.inf).max(1).values
    return {'queries':len(truth),'accuracy':float(correct.float().mean()),'macro_accuracy':float(torch.stack([correct[truth==v].float().mean() for v in truth.unique()]).mean()),'mean_correct_minus_best_wrong':float((true_score-wrong).mean())}


def evaluate(data, z, visual, styles, supports, support, style_z=None, style_logits=None):
    groups = [(i,None,supports[i][:support]) for i in range(len(data.classes))]
    scores, prototypes = p.score_groups(data,z,groups)
    result = {'retrieval':h.conservative_metrics(scores,data.y[data.n:],list(range(len(data.classes))),data.labels[data.n:]),'identity_geometry':geometry(z,data.y,data.n),'style_geometry_on_identity':geometry(z,styles,data.n),'visual_style_probe':style_probe(visual,styles,data.n,data.m.shape[1])}
    if style_z is not None:
        result['relationship_geometry'] = geometry(style_z,styles,data.n)
        known = styles[data.n:]>=0
        result['relationship_prediction'] = style_metrics(style_logits[data.n:][known],styles[data.n:][known])
    return result, prototypes


@torch.no_grad()
def counterfactual(model, data, styles, prototypes, batch):
    ids = torch.where(styles[data.n:] >= 0)[0] + data.n
    if not len(ids): return None
    labels = np.asarray(data.labels)[ids.cpu().numpy()]
    alternatives = {'recorded': [], 'wrong_style': [], 'no_style': []}
    for rows in ids.split(batch):
        x = data.x[rows]; m = data.m[rows]; target = styles[rows]
        wrong = F.one_hot((target + 1) % m.shape[1], m.shape[1]).to(m.dtype)
        for key, meta in [('recorded',m),('wrong_style',wrong),('no_style',torch.zeros_like(m))]:
            z = model(x,meta,meta.ne(0).any(1))['combined']
            alternatives[key].append(z @ prototypes.T)
    result = {key:h.conservative_metrics(torch.cat(value),data.y[ids],list(range(len(data.classes))),labels) for key,value in alternatives.items()}
    result['recorded_minus_wrong_mrr'] = result['recorded']['mrr'] - result['wrong_style']['mrr']
    result['recorded_minus_absent_mrr'] = result['recorded']['mrr'] - result['no_style']['mrr']
    return result


def paired_summary(reports):
    comparisons = [('contrastive_visual','matched_visual'),('contrastive_fused','matched_fused'),('relationship','contrastive_fused'),('relationship','shuffled_relationship')]
    lookup = {(r['seed'],r['arm']):r for r in reports}
    output = []
    for left,right in comparisons:
        for section,field in [('retrieval','mrr'),('retrieval','macro_top_1'),('identity_geometry','distance_gap'),('identity_geometry','neighbour_purity_at_5'),('visual_style_probe','macro_accuracy'),('relationship_prediction','macro_accuracy'),('relationship_geometry','neighbour_purity_at_5'),('metadata_intervention','recorded_minus_wrong_mrr')]:
            deltas = []
            for seed in sorted({r['seed'] for r in reports}):
                a,b=lookup.get((seed,left),{}).get(section),lookup.get((seed,right),{}).get(section)
                if a is not None and b is not None and a.get(field) is not None and b.get(field) is not None:
                    deltas.append({'seed':seed,'delta':a[field]-b[field]})
            if deltas:
                output.append({'comparison':left+' minus '+right,'metric':section+'.'+field,'mean_delta':float(np.mean([d['delta'] for d in deltas])),'per_seed':deltas})
    return output


def projections(output, spaces, data, limit, seed):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    import inspect
    import plotly.graph_objects as go
    try:
        import umap
    except ImportError:
        umap = None
    dest = output/'projections'; dest.mkdir()
    ids = np.sort(np.random.default_rng(seed).choice(np.arange(data.n,len(data.rows)),min(limit,len(data.rows)-data.n),replace=False))
    c.write_json(dest/'sample.json', {'rows':ids.tolist(),'sha256':[data.rows[i]['sha256'] for i in ids]})
    links=[]; silhouettes=[]; skipped=[]
    labels=np.asarray(data.labels)[ids]; styles=np.asarray([r.get('style','') if c.present(r.get('style')) else 'Unknown' for r in data.rows])[ids]
    for name,matrix in spaces.items():
        x = matrix[ids].astype(np.float32)
        for field,lab in [('identity',labels),('style',styles)]:
            counts=Counter(lab); keep=np.asarray([counts[k]>=2 and k!='Unknown' for k in lab]); groups=len(set(lab[keep]))
            value=float(silhouette_score(x[keep],lab[keep],metric='cosine')) if 2<=groups<int(keep.sum()) else None
            silhouettes.append({'space':name,'label':field,'rows':int(keep.sum()),'classes':groups,'silhouette_cosine':value})
        if len(ids)<4: continue
        for method in ('pca','umap','tsne'):
            for dim in (2,3):
                if min(x.shape)<dim: continue
                if method=='umap' and umap is None:
                    skipped.append(f'{name} UMAP {dim}D: umap-learn not installed'); continue
                if method=='pca': points=PCA(n_components=dim,random_state=seed).fit_transform(x)
                elif method=='umap': points=legacy_umap(umap.UMAP, n_components=dim,n_neighbors=min(15,len(ids)-1),metric='cosine',random_state=seed,n_jobs=1,init='random').fit_transform(x)
                else:
                    iteration_key='max_iter' if 'max_iter' in inspect.signature(TSNE).parameters else 'n_iter'
                    points=TSNE(n_components=dim,perplexity=min(30,max(2,(len(ids)-1)/3)),random_state=seed,init='random',learning_rate='auto',**{iteration_key:750}).fit_transform(x)
                fig=go.Figure(); sizes=[]
                for fi,lab in enumerate((labels,styles)):
                    frequent={k for k,_ in Counter(lab).most_common(15)}
                    colour=np.asarray([k if k in frequent else 'Other' for k in lab]); groups=sorted(set(colour)); sizes.append(len(groups))
                    for group in groups:
                        mask=colour==group; hover=[f'{html.escape(labels[j])}<br>Style: {html.escape(styles[j])}<br>Row: {ids[j]}<br>{html.escape(data.rows[ids[j]]["source_document"])}' for j in np.flatnonzero(mask)]
                        args=dict(x=points[mask,0],y=points[mask,1],mode='markers',name=group,visible=fi==0,text=hover,hoverinfo='text',marker={'size':5 if dim==3 else 7,'opacity':.7})
                        fig.add_trace(go.Scatter3d(z=points[mask,2],**args) if dim==3 else go.Scattergl(**args))
                fig.update_layout(title=f'{name} | {method.upper()} {dim}D | validation sample',template='plotly_white',updatemenus=[{'buttons':[{'label':'Colour by symbol','method':'update','args':[{'visible':[True]*sizes[0]+[False]*sizes[1]}]},{'label':'Colour by style','method':'update','args':[{'visible':[False]*sizes[0]+[True]*sizes[1]}]}]}])
                filename=f'{name}-{method}-{dim}d.html'; fig.write_html(dest/filename,include_plotlyjs='directory'); links.append(f'<li><a href="{filename}">{filename}</a></li>')
    c.write_json(dest/'silhouette.json',silhouettes); c.write_json(dest/'skipped.json',skipped)
    (dest/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>Relationship learning: validation projections</h1><p>Same sample across spaces. Exploratory projections, not measures of retrieval accuracy.</p><ul>'+''.join(links)+'</ul><p>'+html.escape('; '.join(skipped))+'</p>',encoding='utf-8')
    return silhouettes


def run(args):
    if args.epochs<1 or args.batch_size<2 or args.dimension<2 or args.support<1 or args.lr<=0 or args.contrast_weight<=0 or args.relationship_weight<=0 or not args.seeds or len(set(args.seeds))!=len(args.seeds) or args.plot_limit<4:
        raise ValueError('Invalid experiment settings')
    data=c.load(SimpleNamespace(cache=args.cache,dataset=None,device=args.device)); styles=style_targets(data)
    views=t.CachedViews(data,args.augmentation)
    supports, matrices, previous, hashes=p.verify_inputs(data,args.training,args.seeds,[args.support])
    common_names=json.loads((args.training/'configuration.json').read_text())['common_cohort_classes']; common=[i for i,name in enumerate(data.classes) if name in common_names]
    doc_names=sorted({r['document_component'] for r in data.rows[:data.n]}); docs={k:i for i,k in enumerate(doc_names)}
    documents=torch.as_tensor([docs[r['document_component']] for r in data.rows[:data.n]],device=data.device)
    if len(doc_names)<2: raise ValueError('At least two reference document components required')
    args.output.mkdir(parents=True,exist_ok=False)
    config={'status':'DEVELOPMENT_ONLY','training_approved':False,'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'source':data.info,'augmentation_hashes':views.hashes,'baseline_hashes':hashes,'implementation':{m.__name__:c.sha(m.__file__) for m in (c,a,t,h,p)},'experiment_sha256':c.sha(__file__),'torch':str(torch.__version__),'numpy':np.__version__,'control':'Shuffle observed reference relationship targets only; preserve missingness and true fusion inputs; validation always uses recorded style.','objective':'Identity CE + 0.5 paired augmentation consistency; cross-document supervised contrastive loss; separate image-derived style head matched to trainable style prototypes. No reserved queries scored.','style_by_partition_document':{part:{doc:dict(Counter(r.get('style','') for r in data.rows if r['partition']==part and r['document_component']==doc)) for doc in sorted({r['document_component'] for r in data.rows if r['partition']==part})} for part in ('reference','validation')},'style_known_reference':int((styles[:data.n]>=0).sum()),'style_known_validation':int((styles[data.n:]>=0).sum()),'metadata_intervention':'On known-style validation queries, compare recorded style with a fixed cyclic wrong style and absent style, using unchanged reference prototypes. No thresholds or weights tuned.','note':'Fixed final epoch, no hyperparameter search. Style is a source label and may proxy source document; not independent historical context.'}
    c.write_json(args.output/'configuration.json',config)
    with (args.output/'occurrence_index.jsonl').open('w',encoding='utf-8') as f:
        for i,row in enumerate(data.rows): f.write(json.dumps({'row':i,'source_record':row},ensure_ascii=False)+'\n')
    reports=[]; spaces={}
    for seed in args.seeds:
        folder=args.output/f'seed-{seed}'; folder.mkdir()
        c.write_json(folder/'support_membership.json',t.support_membership(data,supports[seed]))
        for modality in ('visual','fused'):
            name=f'existing_{modality}'; z=torch.as_tensor(matrices[seed,modality,'pooled_gallery'],device=data.device)
            groups=[(i,None,supports[seed][i][:args.support]) for i in range(len(data.classes))]; scores,_=p.score_groups(data,z,groups)
            p.verify_baseline(p.evaluate(data,scores,common),previous,seed,modality,'pooled_gallery',args.support)
            file=args.training/f'seed-{seed}'/f'{modality}_consistency'/'pooled_gallery'/'occurrence_embeddings.npz'
            with np.load(file,allow_pickle=False) as src: visual=torch.as_tensor(src['visual'].copy(),device=data.device)
            result,_=evaluate(data,z,visual,styles,supports[seed],args.support); reports.append({'seed':seed,'arm':name,**result})
            if seed==args.seeds[0]: spaces[name]=z.cpu().numpy()
        for arm in ARMS:
            target=shuffled_targets(styles,data.n,seed) if arm=='shuffled_relationship' else styles
            model=train(data,views,args,seed,arm,target,documents,folder/arm)
            if arm=='shuffled_relationship':
                np.save(folder/arm/'reference_style_targets.npy',target[:data.n].cpu().numpy(),allow_pickle=False)
            vectors=encode(model,data,views.pooled,args.batch_size)
            result,proto=evaluate(data,vectors['combined'],vectors['visual'],styles,supports[seed],args.support,vectors.get('style'),vectors.get('style_logits'))
            if 'style' in vectors:
                known=styles[:data.n]>=0; result['relationship_target_changed_fraction']=float((target[:data.n][known]!=styles[:data.n][known]).float().mean())
            if arm not in ('matched_visual','contrastive_visual'):
                result['metadata_intervention']=counterfactual(model,data,styles,proto,args.batch_size)
            reports.append({'seed':seed,'arm':arm,**result})
            np.savez_compressed(folder/arm/'embeddings.npz',rows=np.arange(len(data.rows)),**{k:v.cpu().numpy() for k,v in vectors.items()},prototypes=proto.cpu().numpy())
            if seed==args.seeds[0] and arm in ('contrastive_visual','contrastive_fused','relationship','shuffled_relationship'):
                spaces[arm]=vectors['combined'].cpu().numpy()
                if 'style' in vectors: spaces[arm+'_style']=vectors['style'].cpu().numpy()
            print(f'{seed} {arm}: validation MRR {result["retrieval"]["mrr"]:.5f}',flush=True)
            c.write_json(args.output/'partial_results.json',reports)
    keys=('top_1','top_5','top_10','mrr','macro_top_1'); aggregate={}
    for arm in ('existing_visual','existing_fused',*ARMS):
        group=[r for r in reports if r['arm']==arm]; values={}
        for section,fields in [('retrieval',keys),('identity_geometry',('same_distance','different_distance','distance_gap','neighbour_purity_at_5')),('style_geometry_on_identity',('distance_gap','neighbour_purity_at_5')),('visual_style_probe',('accuracy','macro_accuracy')),('relationship_geometry',('distance_gap','neighbour_purity_at_5')),('relationship_prediction',('accuracy','macro_accuracy','mean_correct_minus_best_wrong')),('metadata_intervention',('recorded_minus_wrong_mrr','recorded_minus_absent_mrr'))]:
            for field in fields:
                vals=[r[section][field] for r in group if r.get(section) is not None and r[section].get(field) is not None]
                if vals: values[f'{section}.{field}']={'mean':float(np.mean(vals)),'sd':float(np.std(vals,ddof=1)) if len(vals)>1 else None}
        aggregate[arm]=values
    fields=sorted({k for row in aggregate.values() for k in row})
    with (args.output/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['arm',*fields]); writer.writerows([[arm,*[values.get(k,{}).get('mean','') for k in fields]] for arm,values in aggregate.items()])
    summary={'status':'DEVELOPMENT_ONLY','training_approved':False,'per_seed':reports,'aggregate':aggregate,'paired_comparisons':paired_summary(reports),'note':'Compare matched arms to isolate objectives; existing arms are historical comparators. No test scoring or claims of historical learning. Seeds share validation queries; SD is not sampling uncertainty.'}
    c.write_json(args.output/'summary.json',summary)
    with (args.output/'paired_comparisons.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['comparison','metric','mean_delta','seed_deltas']); writer.writerows([[row['comparison'],row['metric'],row['mean_delta'],json.dumps(row['per_seed'])] for row in summary['paired_comparisons']])
    if not args.no_plots:
        spaces={'raw_siglip2':data.x.cpu().numpy(),**spaces}; projections(args.output,spaces,data,args.plot_limit,args.seeds[0])
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','augmentation','training','output'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',default='auto'); parser.add_argument('--seeds',type=int,nargs='+',default=[17,42,73]); parser.add_argument('--epochs',type=int,default=40); parser.add_argument('--batch-size',type=int,default=128); parser.add_argument('--dimension',type=int,default=256); parser.add_argument('--support',type=int,default=10); parser.add_argument('--lr',type=float,default=.001); parser.add_argument('--contrast-weight',type=float,default=.25); parser.add_argument('--relationship-weight',type=float,default=.5); parser.add_argument('--plot-limit',type=int,default=800); parser.add_argument('--no-plots',action='store_true')
    args=parser.parse_args(); run(args); print('Results:',args.output/'summary.csv')


if __name__=='__main__': main()
