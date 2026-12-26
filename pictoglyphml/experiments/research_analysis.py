"""Paired statistical, data and representation audit of frozen development runs."""
from __future__ import annotations

import argparse
import csv
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import research_common as c
from . import multiple_prototypes as p
from . import explainability as e
from pictoglyphml.analysis import embedding_analysis as b
from . import augmentation_training as t


def csv_out(path, rows):
    if rows:
        e.write_csv(path, rows)
    else:
        path.write_text('', encoding='utf-8')


def bootstrap(delta, groups, replicates, seed):
    """Resample whole validation document components; seed means are paired first."""
    delta = np.asarray(delta, dtype=np.float64)
    if replicates<1 or delta.ndim != 1 or len(delta) != len(groups) or not len(delta) or not np.isfinite(delta).all():
        raise ValueError('Invalid paired bootstrap input')
    _, inverse = np.unique(groups, return_inverse=True)
    n = int(inverse.max()) + 1
    result = dict(delta=float(delta.mean()), components=n, ci_low=None, ci_high=None)
    if n < 2:
        return result
    sums = np.bincount(inverse, weights=delta); counts = np.bincount(inverse)
    rng = np.random.default_rng(seed); samples = []
    for start in range(0, replicates, 256):
        draws = rng.integers(n, size=(min(256, replicates-start), n))
        samples.extend(sums[draws].sum(1)/counts[draws].sum(1))
    result['ci_low'], result['ci_high'] = map(float, np.quantile(samples, [.025, .975]))
    return result


def linear_cka(x, y):
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if len(x) != len(y) or len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('CKA requires matched finite observations')
    x = x-x.mean(0); y = y-y.mean(0)
    denom = np.linalg.norm(x.T@x)*np.linalg.norm(y.T@y)
    return float(np.clip(np.linalg.norm(x.T@y)**2/denom, 0, 1)) if denom > 1e-15 else None


def read_rank_file(data, path):
    result = defaultdict(dict); labels = data.labels; counts = Counter(labels[:data.n])
    for row in c.read_csv(path):
        i = int(row['row']); arm = row['intervention']
        if not data.n <= i < len(data.rows) or i in result[arm]:
            raise ValueError('Invalid or duplicate query row')
        source = data.rows[i]
        if any(row[k] != v for k,v in [('sha256',source['sha256']),('document_component',source['document_component']),('symbol',labels[i])]) or int(row['reference_count']) != counts[labels[i]]:
            raise ValueError('Query identity mismatch')
        rank = int(row['rank'])
        if (rank == 0) != (int(data.y[i]) < 0) or not 0 <= rank <= len(data.classes):
            raise ValueError('Invalid query rank')
        result[arm][i] = row
    expected = set(range(data.n,len(data.rows)))
    if not result or any(set(rows) != expected for rows in result.values()):
        raise ValueError('Incomplete paired query records')
    if 'fused_full' not in result or any(int(row['baseline_rank']) != int(result['fused_full'][i]['rank']) for rows in result.values() for i,row in rows.items()):
        raise ValueError('Inconsistent baseline ranks')
    return {arm: [rows[i] for i in sorted(rows)] for arm,rows in result.items()}


def check_explanations(data, args, hashes):
    conf = json.loads((args.explainability/'configuration.json').read_text())
    if conf['status'] != 'DEVELOPMENT_VALIDATION_ONLY' or conf['support'] != args.support or not set(args.seeds) <= set(conf['seeds']) or not set(args.galleries) <= set(conf['galleries']):
        raise ValueError('Incompatible explainability run')
    for name,value in hashes.items():
        if conf['input_sha256'].get(name) != value:
            raise ValueError(f'Explainability training input hash mismatch: {name}')
    for seed in args.seeds:
        name = f'seed-{seed}/fused_consistency/model.pt'
        if conf['input_sha256'].get(name) != c.sha(args.training/name):
            raise ValueError('Explainability checkpoint mismatch')
    ids = conf['background_rows']
    if not ids or len(set(ids)) != len(ids) or any(not 0 <= i < data.n for i in ids):
        raise ValueError('Invalid explanation background')
    if [{'row':i,'sha256':data.rows[i]['sha256'],'document_component':data.rows[i]['document_component']} for i in ids] != json.loads((args.explainability/'background.json').read_text()):
        raise ValueError('Background index mismatch')
    return conf


def audit(data, output, image_root=None, image_limit=0, seed=2026):
    c.audit_rows(data.rows)
    if any(row['partition'] not in ('reference','validation') for row in data.rows):raise ValueError('Reserved test rows are forbidden')
    fields = ['style','language','material','region','place','period','date_from','date_to','latitude','longitude','culture','religion','trade_routes','description','artefact_id','inscription_id','source_document','document_component','width','height']
    labels = data.labels; class_counts = Counter(labels[:data.n]); vocab = data.info['metadata_vocabulary']; grouped = defaultdict(list)
    for i,r in enumerate(data.rows):
        part = r['partition']; style = r.get('style') if c.present(r.get('style')) else '(missing)'
        for dimension,value in [('all','all'),('symbol',labels[i]),('style',style),('source_document',r['source_document']),('frequency',e.bucket(class_counts[labels[i]]))]:
            grouped[part,dimension,value].append(i)
    coverage=[]; distribution=[]
    encoded = data.m.ne(0).any(1).cpu().numpy()
    for (part,dimension,value), ids in sorted(grouped.items()):
        distribution.append(dict(partition=part, dimension=dimension, value=value, occurrences=len(ids), symbols=len({labels[i] for i in ids}), document_components=len({data.rows[i]['document_component'] for i in ids}), encoded_metadata=int(encoded[ids].sum())))
        for field in fields:
            n = sum(c.present(data.rows[i].get(field)) for i in ids)
            coverage.append(dict(partition=part,dimension=dimension,value=value,field=field,records=len(ids),recorded=n,missing=len(ids)-n,coverage=n/len(ids),encoded_field=field in vocab))
    csv_out(output/'data_distribution.csv',distribution); csv_out(output/'metadata_coverage.csv',coverage)
    style_counts=Counter((r['partition'],labels[i],r.get('style') if c.present(r.get('style')) else '(missing)') for i,r in enumerate(data.rows))
    csv_out(output/'symbol_style_counts.csv',[dict(partition=k[0],symbol=k[1],style=k[2],occurrences=v) for k,v in sorted(style_counts.items())])
    images=[]; failures=[]
    if image_root is not None:
        locator=b.PreviewLocator(image_root); rng=np.random.default_rng(seed)
        for part,ids in [('reference',np.arange(data.n)),('validation',np.arange(data.n,len(data.rows)))]:
            selected = sorted(rng.choice(ids,min(len(ids),image_limit),replace=False)) if image_limit else ids
            for i in selected:
                i=int(i); r=data.rows[i]
                try:
                    path=locator.locate_preview(r)
                    with Image.open(path) as im:
                        if im.width*im.height>100_000_000: raise ValueError('Oversized source')
                        gray=np.asarray(im.convert('L'),dtype=np.float32)
                        small=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
                        dhash=int(''.join('1' if v else '0' for v in (small[:,1:]>small[:,:-1]).ravel()),2)
                        images.append(dict(row=i,sha256=r['sha256'],partition=part,symbol=labels[i],width=im.width,height=im.height,aspect_ratio=im.width/im.height,mean_intensity=float(gray.mean()),contrast_std=float(gray.std()),dhash=f'{dhash:016x}'))
                except (OSError,ValueError) as exc:
                    failures.append(dict(row=i,sha256=r['sha256'],error=str(exc)))
            print(f'Image audit {part}: {len(selected)} attempted',flush=True)
        csv_out(output/'image_quality.csv',images); csv_out(output/'image_audit_failures.csv',failures)
        refs=[r for r in images if r['partition']=='reference']; queries=[r for r in images if r['partition']=='validation']; candidates=[]
        ref_hash=[int(r['dhash'],16) for r in refs]
        for q in queries:
            v=int(q['dhash'],16)
            matches=sorted(((v^h).bit_count(),j) for j,h in enumerate(ref_hash) if (v^h).bit_count()<=3)
            for dist,j in matches[:5]:
                r=refs[j]; candidates.append(dict(query_row=q['row'],reference_row=r['row'],query_sha256=q['sha256'],reference_sha256=r['sha256'],query_symbol=q['symbol'],reference_symbol=r['symbol'],hamming_distance=dist,total_candidates=len(matches)))
        csv_out(output/'perceptual_duplicate_candidates.csv',candidates)
    return dict(reference=data.n,validation=len(data.rows)-data.n,reference_classes=len(data.classes),validation_components=len({r['document_component'] for r in data.rows[data.n:]}),encoded_fields=list(vocab),image_audit_requested=image_root is not None,image_limit_per_partition=image_limit,images_checked=len(images),image_failures=len(failures),exact_cross_partition_sha_matches=0)


def geometry(data, matrix, k=5):
    """Full reference gallery, original high-dimensional cosine distances."""
    x=torch.as_tensor(matrix,device=data.device,dtype=torch.float32); norms=x.norm(dim=1).cpu().numpy(); x=torch.nn.functional.normalize(x,dim=1); labels=data.y.cpu().numpy()
    rows=[]; nearest=[]; names=data.labels; available=norms[:data.n]>1e-8
    if not available.any():return rows,nearest
    n=min(k,int(available.sum()))
    for start in range(data.n,len(x),64):
        ids=list(range(start,min(start+64,len(x)))); scores=(x[ids]@x[:data.n].T).cpu().numpy()
        for i,s in zip(ids,scores):
            if norms[i]<=1e-8:continue
            same=(labels[:data.n]==labels[i])&available; other=(~same)&available
            if not same.any() or not other.any():continue
            s[~available]=-np.inf; threshold=np.partition(s,len(s)-n)[len(s)-n]; above=s>threshold+1e-7; tied=(s>=threshold-1e-7)&~above
            remaining=n-int(above.sum()); purity=(int((same&above).sum())+remaining*float((same&tied).sum())/max(1,int(tied.sum())))/n
            rows.append(dict(row=i,symbol=names[i],mean_same_distance=float(1-s[same].mean()),mean_other_distance=float(1-s[other].mean()),nearest_same=float(s[same].max()),nearest_other=float(s[other].max()),knn_purity=purity))
            idx=int(s.argmax());nearest.append(dict(query_row=i,reference_row=idx,cosine=float(s[idx]),best_ties=int((s>=s[idx]-1e-7).sum())))
    return rows,nearest


def risk_coverage(ranks, confidence):
    ranks=np.asarray(ranks); confidence=np.asarray(confidence)
    if len(ranks)!=len(confidence) or not len(ranks) or not np.isfinite(confidence).all(): raise ValueError('Invalid confidence input')
    order=np.argsort(-confidence,kind='stable'); errors=(ranks[order]!=1).cumsum(); conf=confidence[order]
    ends=np.flatnonzero(np.r_[conf[:-1]!=conf[1:],True]); out=[]
    for end in ends:
        n=int(end)+1; out.append(dict(accepted=n,coverage=n/len(ranks),risk=float(errors[end]/n),threshold=float(conf[end])))
    return out


def quantiles(values):
    v=np.asarray(values,dtype=float)
    return dict(mean=float(v.mean()),mean_abs=float(np.abs(v).mean()),q05=float(np.quantile(v,.05)),q25=float(np.quantile(v,.25)),median=float(np.median(v)),q75=float(np.quantile(v,.75)),q95=float(np.quantile(v,.95)),negative_fraction=float((v< -1e-7).mean()))


def report(output, audit_result, paired, distributions, geometry_summary, uncertainty, cka, risks, stability):
    def table(rows,limit=100):
        if not rows:return '<p>No rows.</p>'
        keys=list(rows[0]); esc=lambda v: html.escape(f'{v:.5f}' if isinstance(v,float) else str(v) if v is not None else 'undefined')
        return '<div class="scroll"><table><tr>'+''.join(f'<th>{esc(k)}</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join(f'<td>{esc(r[k])}</td>' for k in keys)+'</tr>' for r in rows[:limit])+'</table></div>'
    page='<!doctype html><meta charset="utf-8"><title>PictoGlyph research audit</title><style>body{font:15px system-ui;color:#263d43;background:#f2f1ed;margin:0}header{background:#263d43;color:white;padding:24px}main{max-width:1400px;margin:auto;padding:20px}section{background:white;padding:18px;margin-bottom:14px;border-radius:8px}table{border-collapse:collapse;font-size:13px}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}th{background:#e5e9e5}.scroll{overflow:auto}a{color:#346b74}</style><header><h1>PictoGlyph · Research analysis</h1>Development validation only</header><main>'
    for title,rows in [('Data audit',[audit_result]),('Paired estimates and document bootstrap',paired),('SHAP distributions',distributions),('High-dimensional geometry',geometry_summary),('Selective retrieval (descriptive)',uncertainty)]:
        page+=f'<section><h2>{title}</h2>{table(rows)}</section>'
    import plotly.graph_objects as go
    from plotly.offline import get_plotlyjs
    (output/'plotly.min.js').write_text(get_plotlyjs(),encoding='utf-8')
    page+='<script src="plotly.min.js"></script>'
    charts=[]
    for gallery in sorted({r['gallery'] for r in distributions}):
        fig=go.Figure()
        for r in distributions:
            if r['gallery']==gallery and r['feature']=='metadata_shap' and r['bucket']!='all':
                fig.add_trace(go.Box(name=r['bucket'],q1=[r['q25']],median=[r['median']],q3=[r['q75']],lowerfence=[r['q05']],upperfence=[r['q95']],mean=[r['mean']],boxpoints=False))
        fig.update_layout(title=f'{gallery}: metadata SHAP (whiskers: 5th–95th percentiles)',yaxis_title='Fixed-rival cosine margin contribution',showlegend=False)
        charts.append(fig)
        for seed in sorted({r['seed'] for r in cka}):
            rows=[r for r in cka if r['seed']==seed and r['gallery']==gallery and r['subset']=='validation_metadata_present']
            names=list(dict.fromkeys(r['left'] for r in rows)); matrix={}
            for r in rows:matrix[r['left'],r['right']]=matrix[r['right'],r['left']]=r['linear_cka']
            if names:
                fig=go.Figure(go.Heatmap(x=names,y=names,z=[[matrix.get((a,b)) for b in names] for a in names],zmin=0,zmax=1,colorscale='Viridis',texttemplate='%{z:.2f}'))
                fig.update_layout(title=f'{gallery}, seed {seed}: linear CKA, matched metadata-present queries');charts.append(fig)
        fig=go.Figure()
        seed=min(r['seed'] for r in risks)
        for signal in sorted({r['signal'] for r in risks}):
            rows=[r for r in risks if r['gallery']==gallery and r['seed']==seed and r['arm']=='fused' and r['signal']==signal]
            if rows:fig.add_trace(go.Scatter(x=[r['coverage'] for r in rows],y=[r['risk'] for r in rows],mode='lines',name=signal))
        fig.update_layout(title=f'{gallery}, seed {seed}: selective retrieval (not calibrated)',xaxis_title='Coverage',yaxis_title='Error rate');charts.append(fig)
    for fig in charts:page+='<section>'+fig.to_html(full_html=False,include_plotlyjs=False,config={'responsive':True})+'</section>'
    stability_summary=[]
    for gallery in sorted({r['gallery'] for r in stability}):
        for bucket in ['all',*sorted({r['bucket'] for r in stability})]:
            rows=[r for r in stability if r['gallery']==gallery and (bucket=='all' or r['bucket']==bucket)]
            if rows:stability_summary.append(dict(gallery=gallery,bucket=bucket,explanations=len(rows),mean_sign_agreement=float(np.mean([r['sign_agreement'] for r in rows])),all_backgrounds_same_sign=float(np.mean([r['all_backgrounds_same_sign'] for r in rows]))))
    csv_out(output/'shap_stability_summary.csv',stability_summary)
    page+='<section><h2>SHAP background sign stability</h2>'+table(stability_summary)+'</section>'
    page+='<section><h2>Output files</h2>'+''.join(f'<p><a href="{html.escape(f.name)}">{html.escape(f.name)}</a></p>' for f in sorted(output.glob('*.csv')) if f.stat().st_size)+'</section></main>'
    (output/'index.html').write_text(page,encoding='utf-8')


def run(data,args):
    if args.bootstrap<1 or args.background_repeats<1 or args.background<1 or args.batch_size<1 or args.image_limit<0 or not args.seeds or len(set(args.seeds))!=len(args.seeds) or not args.galleries or len(set(args.galleries))!=len(args.galleries): raise ValueError('Invalid analysis settings')
    supports,matrices,previous,hashes=p.verify_inputs(data,args.training,args.seeds,[args.support]); config=check_explanations(data,args,hashes)
    views=None
    if 'pooled_gallery' in args.galleries:
        if args.augmentation is None:raise ValueError('Pooled gallery requires --augmentation')
        views=t.CachedViews(data,args.augmentation)
        if views.hashes!=config['augmentation_sha256']:raise ValueError('Explainability augmentation hash mismatch')
    common=[i for i,s in enumerate(data.classes) if s in json.loads((args.training/'configuration.json').read_text())['common_cohort_classes']]
    args.output.mkdir(parents=True,exist_ok=False); audit_result=audit(data,args.output,args.image_root,args.image_limit,args.analysis_seed)
    print('Data audit complete',flush=True)
    counts=Counter(data.labels[:data.n]); labels=data.labels[data.n:]; buckets=np.array([e.bucket(counts[x]) for x in labels]); components=np.array([r['document_component'] for r in data.rows[data.n:]])
    xq,mq=data.x[data.n:],data.m[data.n:]; y=data.y[data.n:]; valid=y>=0; vi=np.flatnonzero(valid.cpu().numpy()); query_ids=np.arange(data.n,len(data.rows)); groups_for_stats=defaultdict(list); transition=[]; shap_rows=[]; stability=[]; cka=[]; geometry_summary=[]; geo_rows=[]; near=[]; risks=[]; risk_points=[]; uncertainty_rows=[]; source_hashes={}; bg_manifest=[]
    for seed in args.seeds:
        model=e.load_model(data,args.training/f'seed-{seed}/fused_consistency/model.pt')
        groups=[(j,None,supports[seed][j][:args.support]) for j in range(len(data.classes))]
        for gallery in args.galleries:
            folder=args.explainability/f'seed-{seed}'/gallery; path=folder/'query_interventions.csv'; source_hashes[str(path.relative_to(args.explainability))]=c.sha(path); records=read_rank_file(data,path)
            z=torch.as_tensor(matrices[seed,'fused',gallery],device=data.device); visual=torch.as_tensor(matrices[seed,'visual',gallery],device=data.device)
            base,proto=p.score_groups(data,z,groups); vs,_=p.score_groups(data,visual,groups)
            for arm,scores,modality in [('fused_full',base,'fused'),('independent_visual',vs,'visual')]:
                p.verify_baseline(p.evaluate(data,scores,common),previous,seed,modality,gallery,args.support)
                if not np.array_equal(e.ranks(scores,y).cpu().numpy(),[int(r['rank']) for r in records[arm]]):raise ValueError('Saved query ranks do not reproduce baseline')
            base_rank=e.ranks(base,y).cpu().numpy(); rivals=e.fixed_rivals(base,y); contrast=proto[y.clamp_min(0)]-proto[rivals]; qz=torch.nn.functional.normalize(z[data.n:],dim=1)
            if not torch.allclose(e.encode(model,xq,mq,args.batch_size),qz,atol=2e-5,rtol=2e-5):raise ValueError('Checkpoint query vectors mismatch')
            matrix=data.x if gallery=='original_gallery' else views.pooled
            missing=e.encode(model,matrix,torch.zeros_like(data.m),args.batch_size); _,missing_proto=p.score_groups(data,missing,groups)
            intervention_scores={'query_metadata_removed':missing[data.n:]@proto.T,'reference_metadata_removed':qz@missing_proto.T,'both_metadata_removed':missing[data.n:]@missing_proto.T}
            for name,signature in e.signatures(data):intervention_scores['query_substitute:'+name]=e.encode(model,xq,signature.expand_as(mq),args.batch_size)@proto.T
            if set(records)!={'fused_full','independent_visual',*intervention_scores}:raise ValueError('Missing or unknown intervention')
            for arm,scores in intervention_scores.items():
                if not np.array_equal(e.ranks(scores,y).cpu().numpy(),[int(r['rank']) for r in records[arm]]):raise ValueError('Intervention ranks differ: '+arm)
            style_groups=[(j,style,ids) for j,_,members in groups for style,ids in p.style_groups(data,members)]; style_scores,_=p.score_groups(data,z,style_groups)
            alternatives={arm:np.array([int(r['rank']) for r in rows]) for arm,rows in records.items() if arm!='fused_full'}; alternatives['style_prototypes']=e.ranks(style_scores,y).cpu().numpy()
            for arm,r in alternatives.items():
                for metric,fn in [('top_1',lambda a:(a==1).astype(float)),('mrr',lambda a:1/np.where(a>0,a,np.inf))]:groups_for_stats[gallery,arm,metric].append(fn(base_rank)-fn(r))
                for j,i in enumerate(query_ids):transition.append(dict(seed=seed,gallery=gallery,comparison=arm,row=int(i),sha256=data.rows[i]['sha256'],document_component=components[j],symbol=labels[j],bucket=buckets[j],full_rank=int(base_rank[j]),comparison_rank=int(r[j]),rank_change=int(r[j]-base_rank[j]) if r[j]>0 and base_rank[j]>0 else None,full_correct=int(base_rank[j]==1),comparison_correct=int(r[j]==1)))
            path=folder/'modality_shap.csv'; source_hashes[str(path.relative_to(args.explainability))]=c.sha(path); original={}
            for r in c.read_csv(path):
                i=int(r['row'])
                if i in original or i not in query_ids[vi] or r['sha256']!=data.rows[i]['sha256'] or r['symbol']!=labels[i-data.n]:raise ValueError('SHAP query identity mismatch')
                original[i]=r
            if set(original)!=set(query_ids[vi]):raise ValueError('Missing SHAP records')
            baseline_bg=config['background_rows']; ids_list=[baseline_bg]
            for repeat in range(args.background_repeats):ids_list.append(np.random.default_rng(np.random.SeedSequence([args.analysis_seed,repeat,991])).choice(data.n,min(data.n,args.background),replace=False).tolist())
            values=[]
            for repeat,ids in enumerate(ids_list):
                sel=data.subset(ids); out,_=e.modality_shap(model,xq,mq,qz,contrast,data.x[sel],data.m[sel],args.batch_size); v=out['metadata_shap'].cpu().numpy()[vi]; values.append(v)
                if repeat==0:
                    for key in ['image_shap','metadata_shap','full_margin','background_margin']:
                        if not np.allclose(out[key].cpu().numpy()[vi],[float(original[i][key]) for i in query_ids[vi]],atol=3e-6,rtol=3e-5):raise ValueError('Saved SHAP baseline differs')
                bg_manifest.append(dict(seed=seed,gallery=gallery,repeat=repeat,rows=ids,sha256=[data.rows[i]['sha256'] for i in ids]))
                for jj,j in enumerate(vi):shap_rows.append(dict(seed=seed,gallery=gallery,background=repeat,row=int(query_ids[j]),symbol=labels[j],bucket=buckets[j],metadata_shap=float(v[jj]),image_shap=float(out['image_shap'][j]),interaction=float(out['interaction'][j])))
            array=np.stack(values); sign=lambda a: np.where(a>1e-7,1,np.where(a< -1e-7,-1,0))
            for jj,j in enumerate(vi):stability.append(dict(seed=seed,gallery=gallery,row=int(query_ids[j]),symbol=labels[j],bucket=buckets[j],original_metadata_shap=float(array[0,jj]),resampled_mean=float(array[1:,jj].mean()),resampled_std=float(array[1:,jj].std()),sign_agreement=float((sign(array[1:,jj])==sign(array[0,jj])).mean()),all_backgrounds_same_sign=bool(np.all(sign(array[:,jj])==sign(array[0,jj])))))
            branch=args.training/f'seed-{seed}/fused_consistency'/gallery/'occurrence_embeddings.npz'; spaces={'raw':data.x.cpu().numpy(),'visual':visual.cpu().numpy(),'fused_visual':b.load_branch(data,branch,'visual'),'metadata':b.load_branch(data,branch,'metadata'),'fused':z.cpu().numpy()}
            for subset,ids in [('validation_all',query_ids),('validation_metadata_present',query_ids[mq.ne(0).any(1).cpu().numpy()])]:
                available={k:v for k,v in spaces.items() if k!='metadata' or subset.endswith('present')}
                for i,(left,x) in enumerate(available.items()):
                    for right,yy in list(available.items())[i:]:
                        cka.append(dict(seed=seed,gallery=gallery,subset=subset,rows=len(ids),left=left,right=right,linear_cka=linear_cka(x[ids],yy[ids]) if len(ids)>1 else None))
            class_spaces={}
            for name,matrix in spaces.items():
                if name=='metadata':continue
                means=np.stack([matrix[members].mean(0) for _,_,members in groups]);norms=np.linalg.norm(means,axis=1,keepdims=True)
                if np.any(norms<1e-8):raise ValueError('Invalid collective representation')
                class_spaces[name]=means/norms
            if not np.allclose(class_spaces['fused'],proto.cpu().numpy(),atol=2e-5,rtol=2e-5):raise ValueError('Collective CKA prototype mismatch')
            for i,(left,x) in enumerate(class_spaces.items()):
                for right,yy in list(class_spaces.items())[i:]:cka.append(dict(seed=seed,gallery=gallery,subset='reference_class_prototypes',rows=len(x),left=left,right=right,linear_cka=linear_cka(x,yy)))
            for space,matrix in spaces.items():
                rows,nn=geometry(data,matrix)
                for row in rows:geo_rows.append(dict(seed=seed,gallery=gallery,space=space,**row))
                if space=='raw' and seed==args.seeds[0] and gallery==args.galleries[0]:near=nn
                for bucket in ['all',*sorted(set(buckets))]:
                    selected=[r for r in rows if bucket=='all' or buckets[r['row']-data.n]==bucket]
                    if selected:geometry_summary.append(dict(seed=seed,gallery=gallery,space=space,bucket=bucket,queries=len(selected),**{key:float(np.mean([r[key] for r in selected])) for key in ['mean_same_distance','mean_other_distance','nearest_same','nearest_other','knn_purity']}))
            for arm,s in [('fused',base),('visual',vs)]:
                best=s.topk(2,dim=1); ranks=e.ranks(s,y).cpu().numpy(); agree=(base.argmax(1)==vs.argmax(1)).cpu().numpy(); predicted=s.argmax(1).cpu().numpy()
                member_matrix=z if arm=='fused' else visual
                dispersion=1-torch.stack([member_matrix[members].mean(0).norm() for _,_,members in groups]).cpu().numpy()
                signals={'prototype_concentration':1-dispersion[predicted],'top_score':best.values[:,0].cpu().numpy(),'top_two_margin':(best.values[:,0]-best.values[:,1]).cpu().numpy(),'model_agreement':agree.astype(float),'predicted_support':np.array([len(groups[j][2]) for j in predicted],dtype=float)}
                for j,i in enumerate(query_ids):uncertainty_rows.append(dict(seed=seed,gallery=gallery,arm=arm,row=int(i),rank=int(ranks[j]),predicted=data.classes[predicted[j]],**{k:float(v[j]) for k,v in signals.items()}))
                for signal,confidence in signals.items():
                    curve=risk_coverage(ranks,confidence)
                    for row in curve:risks.append(dict(seed=seed,gallery=gallery,arm=arm,signal=signal,**row))
                    for goal in [.25,.5,.75,1.]:
                        point=next(r for r in curve if r['coverage']>=goal);risk_points.append(dict(seed=seed,gallery=gallery,arm=arm,signal=signal,requested_coverage=goal,**point))
            print(f'{seed} {gallery}: paired comparisons, SHAP sensitivity, CKA, geometry and risk curves complete',flush=True)
    paired=[]
    for (gallery,arm,metric),values in sorted(groups_for_stats.items()):
        if len(values)!=len(args.seeds):raise ValueError('Missing paired seed')
        delta=np.mean(values,axis=0)
        for bucket in ['all',*sorted(set(buckets))]:
            sel=np.ones(len(delta),bool) if bucket=='all' else buckets==bucket
            paired.append(dict(gallery=gallery,comparison=arm,metric=metric,bucket=bucket,queries=int(sel.sum()),class_equal_delta=float(np.mean([delta[sel & (np.asarray(labels)==label)].mean() for label in sorted(set(np.asarray(labels)[sel]))])),**bootstrap(delta[sel],components[sel],args.bootstrap,args.analysis_seed)))
    paired_groups=[]
    subgroup=defaultdict(list)
    encoded_present=data.m.ne(0).any(1).cpu().numpy()
    for row in transition:
        source=data.rows[row['row']]
        style=source.get('style') if c.present(source.get('style')) else '(missing)'
        for dimension,value in [('symbol',row['symbol']),('style',style),('source_document',source['source_document']),('frequency',row['bucket']),('metadata_presence','present' if encoded_present[row['row']] else 'missing')]:
            subgroup[row['gallery'],row['comparison'],dimension,value].append(row)
    for (gallery,arm,dimension,value),items in sorted(subgroup.items()):
        baseline=np.array([r['full_rank'] for r in items]); other=np.array([r['comparison_rank'] for r in items]); correct=baseline==1; alternative=other==1
        paired_groups.append(dict(gallery=gallery,comparison=arm,dimension=dimension,value=value,queries=len({r['row'] for r in items}),seeds=len({r['seed'] for r in items}),full_top_1=float(correct.mean()),alternative_top_1=float(alternative.mean()),top_1_delta=float(correct.mean()-alternative.mean()),mrr_delta=float(np.mean(1/np.where(baseline>0,baseline,np.inf)-1/np.where(other>0,other,np.inf))),full_correct_alternative_wrong=int((correct&~alternative).sum()),full_wrong_alternative_correct=int((~correct&alternative).sum())))
    csv_out(args.output/'paired_subgroups.csv',paired_groups)
    distributions=[]
    for gallery in args.galleries:
        for bucket in ['all',*sorted(set(buckets))]:
            selected=[r for r in shap_rows if r['gallery']==gallery and r['background']==0 and (bucket=='all' or r['bucket']==bucket)]
            if selected:
                for feature in ['image_shap','metadata_shap','interaction']:distributions.append(dict(gallery=gallery,bucket=bucket,feature=feature,explanations=len(selected),**quantiles([r[feature] for r in selected])))
    for name,rows in [('paired_bootstrap',paired),('paired_transitions',transition),('shap_background_values',shap_rows),('shap_stability',stability),('shap_distributions',distributions),('cka',cka),('embedding_geometry',geo_rows),('embedding_geometry_summary',geometry_summary),('raw_nearest_candidates',near),('risk_coverage',risks),('risk_coverage_points',risk_points),('uncertainty_queries',uncertainty_rows)]:csv_out(args.output/(name+'.csv'),rows)
    c.write_json(args.output/'backgrounds.json',bg_manifest); c.write_json(args.output/'configuration.json',dict(status='DEVELOPMENT_VALIDATION_ONLY',training_sha256=hashes,explainability_sha256=source_hashes,explainability_configuration_sha256=c.sha(args.explainability/'configuration.json'),implementation_sha256=c.sha(__file__),settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},audit=audit_result,notes=['Bootstrap: paired seed-mean query-weighted deltas, resampled document components, percentile intervals, descriptive not multiplicity adjusted; conditional on fitted models and fixed validation split. Class-equal delta is a separate point estimate, not covered by these intervals.','CKA: matched validation occurrences and matched reference-only class prototypes; metadata missing excluded in present subset. Raw uses original vectors even for pooled gallery. Geometry: all references, cosine, equal boundary ties averaged.','Risk curves: uncalibrated confidence signals, descriptive validation only; no threshold selected for deployment.','Perceptual hashes and nearest raw embedding scores are review candidates only, not verified duplicates.','Coverage is recorded-field presence, not historical verification. Audit covers eligible reference/validation rows only, not rejected or reserved records. Image audit scans selected original images only.','No reserved test images or vectors read.']))
    report(args.output,audit_result,[r for r in paired if r['bucket']=='all'],distributions,[r for r in geometry_summary if r['bucket']=='all'],[r for r in risk_points if r['requested_coverage']==.5],cka,risks,stability);print('Open',args.output/'index.html',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','training','explainability','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--augmentation',type=Path);parser.add_argument('--image-root',type=Path);parser.add_argument('--image-limit',type=int,default=1000,help='Per partition; zero scans all original images if image root supplied')
    parser.add_argument('--seeds',nargs='+',type=int,default=[17,42,73]);parser.add_argument('--galleries',nargs='+',choices=p.GALLERIES,default=list(p.GALLERIES));parser.add_argument('--support',type=int,default=10);parser.add_argument('--bootstrap',type=int,default=2000);parser.add_argument('--background',type=int,default=32);parser.add_argument('--background-repeats',type=int,default=4);parser.add_argument('--analysis-seed',type=int,default=2026);parser.add_argument('--batch-size',type=int,default=256);parser.add_argument('--device',default='auto');args=parser.parse_args();args.dataset=None;run(c.load(args),args)


if __name__=='__main__':main()
