"""Read-only charts of existing PictoGlyph audit, split and observation evidence."""
from __future__ import annotations

from pictoglyphml.analysis.umap_policy import legacy_umap
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def chart(title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(10, 4.6), layout='constrained')
    ax.set_title(title, fontsize=17); ax.set_xlabel(xlabel, fontsize=14); ax.set_ylabel(ylabel, fontsize=14); ax.tick_params(labelsize=12)
    return fig, ax


def horizontal(title, values, xlabel='Records', limit=25):
    fig, ax = chart(title, xlabel, '')
    pairs = sorted(values.items(), key=lambda p: (-p[1], str(p[0])))[:limit][::-1]
    ax.barh([str(k) for k, _ in pairs], [v for _, v in pairs])
    return fig


def split_figures(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r.get('benchmark_status') == 'ELIGIBLE']
    if not rows:
        return {}
    partitions = Counter(r['partition'] for r in rows)
    counts = Counter(r['gardiner_label'] for r in rows if r['partition'] == 'reference' and r.get('gardiner_label'))
    if not counts:
        return {'partitions': horizontal('Eligible benchmark partitions', partitions)}
    vals = np.array(sorted(counts.values(), reverse=True))
    figures = {'partitions': horizontal('Eligible benchmark partitions', partitions), 'class_frequency': horizontal('Reference: 25 most frequent sign classes', counts)}
    fig, ax = chart('Reference class rank–frequency (long tail)', 'Class rank', 'Images per class'); ax.plot(np.arange(1, len(vals)+1), vals); ax.set_yscale('log'); figures['long_tail'] = fig
    fig, ax = chart('Reference support distribution', 'Support count interval', 'Number of classes')
    intervals = [(1,1),(2,5),(6,10),(11,25),(26,50),(51,100),(101,np.inf)]
    ax.bar(['1','2–5','6–10','11–25','26–50','51–100','101+'], [np.count_nonzero((vals>=a)&(vals<=b)) for a,b in intervals]); figures['support_bands']=fig
    fig, ax=chart('Concentration of reference samples', 'Cumulative share of classes (most frequent first)', 'Cumulative share of images'); ax.plot(np.arange(1,len(vals)+1)/len(vals),np.cumsum(vals)/vals.sum(),label='Observed'); ax.plot([0,1],[0,1],linestyle='--',label='Equal class sizes'); ax.legend(); figures['concentration']=fig
    top=[k for k,_ in counts.most_common(15)]; parts=sorted(partitions); matrix=np.array([[sum(r['partition']==p and r.get('gardiner_label')==k for r in rows) for p in parts] for k in top]); fig,ax=chart('Top reference classes across partitions','Partition','Gardiner label'); im=ax.imshow(np.log1p(matrix),aspect='auto'); ax.set_xticks(range(len(parts)),parts); ax.set_yticks(range(len(top)),top); fig.colorbar(im,ax=ax,label='log(1 + count)'); figures['class_partition']=fig
    documents=Counter(r.get('document_component') or r.get('source_document') for r in rows if r['partition']=='reference' and (r.get('document_component') or r.get('source_document')))
    if documents: figures['document_frequency']=horizontal('Reference document concentration (top 25)',documents)
    return figures


def audit_figures(summary):
    if summary.get('status') != 'LIBRARY_COVERAGE_AUDIT':
        raise ValueError('Expected a completed library audit')
    image_states=('hashed_image','image_not_hashed','reserved_image','image_size_excluded','image_read_error')
    cols=summary.get('collections',{}); totals={k:sum(v.get(s,0) for s in image_states) for k,v in cols.items()}; figures={}
    if totals: figures['collections']=horizontal('Image occurrences by collection (not unique)',totals)
    states={k:summary.get('counts',{}).get(k,0) for k in image_states}
    if sum(states.values()): figures['image_status']=horizontal('Inventory image occurrence status',states)
    n=summary.get('unique_hashed_images',0); m=summary.get('unique_hashed_images_with_indexed_vector',0)
    if n:
        if not 0<=m<=n: raise ValueError('Inconsistent hashed counts')
        figures['hashed_coverage']=horizontal('Unique hashed subset: indexed vector coverage',{'Indexed vector':m,'No indexed vector found':n-m})
    return figures


def observation_figures(snapshot):
    rows=snapshot.get('records',[])
    if not rows: return {}
    fields=('style','material','region','period','site','language','script','trade_route','religion','chronology')
    groups=Counter(str(r.get('source_id') or 'unknown') for r in rows)
    figures={'observation_sources':horizontal('Observation records by source',groups)}
    status=('usable','unverified or conflicting','missing'); matrix=np.zeros((len(fields),3),int)
    for r in rows:
        for i,f in enumerate(fields):
            a=[v for v in r.get('metadata_assertions',[]) if v.get('field')==f]
            usable={str(v['value']).strip().casefold() for v in a if v.get('status') in ('VERIFIED','SOURCE_RECORDED') and v.get('scope') in ('SOURCE_RECORD','OBSERVATION') and v.get('value') is not None} - {'','unknown','uncertain','none','null','n/a','?','-','not recorded'}
            matrix[i,0 if len(usable)==1 else 1 if a else 2]+=1
    fig,ax=chart('Contextual metadata coverage by observation','Share of observations (%)','Field'); base=np.zeros(len(fields));
    for j,s in enumerate(status):
        values=100*matrix[:,j]/len(rows); ax.barh(fields,values,left=base,label=s); base+=values
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=3); figures['metadata_coverage']=fig
    return figures


def geometry_figures(vectors, groups, seed=2026, limit=3000):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    x=np.asarray(vectors,dtype=float); labels=np.asarray(groups).astype(str)
    if x.ndim!=2 or len(x)!=len(labels) or not np.isfinite(x).all(): raise ValueError('Invalid geometry input')
    if len(x)<4 or x.shape[1]<2: return {}
    ids=np.sort(np.random.default_rng(seed).choice(len(x),min(limit,len(x)),replace=False)); x=x[ids]; labels=labels[ids]
    pca=PCA(n_components=min(50,len(x),x.shape[1]),random_state=seed); reduced=pca.fit_transform(x); figures={}
    fig,ax=chart('PCA explained variance (sample)','Principal component','Cumulative explained variance'); ax.plot(np.arange(1,len(pca.explained_variance_ratio_)+1),np.cumsum(pca.explained_variance_ratio_)); figures['pca_variance']=fig
    top={k for k,_ in Counter(labels).most_common(10)}; display_labels=np.array([k if k in top else 'Other' for k in labels]); coords={'pca':reduced[:,:2]}
    if len(x)>=10: coords['tsne']=TSNE(n_components=2,perplexity=min(30,max(2,(len(x)-1)//3)),init='pca',learning_rate='auto',random_state=seed).fit_transform(reduced)
    try:
        import umap
    except ImportError: pass
    else:
        if len(x)>=10: coords['umap']=legacy_umap(umap.UMAP, n_components=2,n_neighbors=min(15,len(x)-1),random_state=seed).fit_transform(x)
    for key,z in coords.items():
        fig,ax=chart(f'{key.upper()} — {len(x):,} sampled observations','Component 1','Component 2');
        for label in sorted(set(display_labels)):
            mask=display_labels==label; ax.scatter(z[mask,0],z[mask,1],s=8,alpha=.55,label=label)
        ax.legend(fontsize=11,loc='upper left',bbox_to_anchor=(1.01,1)); figures[key]=fig
    return figures


def learning_figures(report):
    runs=report.get('runs',[]); figures={}
    if not runs:return figures
    fig,ax=chart('Train objective by model and seed','Epoch','Training loss')
    for r in runs: ax.plot([h['epoch'] for h in r['history']],[h['loss'] for h in r['history']],label=f"{r['arm']} / {r['seed']}",alpha=.75)
    ax.legend(fontsize=7); figures['training_loss']=fig
    fig,ax=chart('Validation MRR by support count','Maximum documents per class','Mean reciprocal rank')
    arms=sorted({r['arm'] for r in runs}); supports=sorted({int(k) for r in runs for k in r['metrics']})
    for arm in arms:
        vals=[[r['metrics'][str(k)]['mrr'] for r in runs if r['arm']==arm and str(k) in r['metrics']] for k in supports]; ax.errorbar(supports,[np.mean(v) for v in vals],yerr=[np.std(v,ddof=1) if len(v)>1 else 0 for v in vals],marker='o',label=arm)
    ax.set_ylim(0,1.05); ax.legend(); figures['support_mrr']=fig
    return figures


def output_figures(report):
    runs=report.get('runs',[]); raw=report.get('raw_crop',[]); figures={}
    if not runs:return figures
    groups={'Raw crop':raw}
    for r in runs:groups.setdefault(r['arm'],[]).append(r)
    support=max(int(k) for r in runs for k in r['metrics']); names=list(groups); scores=['top1','top5','top10','mrr','macro_top1']; fig,ax=chart(f'Validation metrics — up to {support} reference documents per class','Metric','Score'); x=np.arange(len(scores)); width=.8/len(names)
    for i,name in enumerate(names):
        vals=[[r['metrics'][str(support)][k] for r in groups[name]] for k in scores]; ax.bar(x+(i-(len(names)-1)/2)*width,[np.mean(v) for v in vals],width,label=name,yerr=[np.std(v,ddof=1) if len(v)>1 else 0 for v in vals])
    ax.set_xticks(x,scores); ax.set_ylim(0,1.1); ax.legend(fontsize=8); figures['validation_comparison']=fig
    return figures


def gate_figures(path):
    with np.load(path,allow_pickle=False) as d: g=np.asarray(d['gate']).reshape(-1); part=d['partition'].astype(str)
    if len(g)!=len(part) or not np.isfinite(g).all() or np.any((g<0)|(g>1)):raise ValueError('Invalid gates')
    fig,ax=chart('Learned fusion gate distribution (not a causal explanation)','Gate value','Observations')
    for p in sorted(set(part)):ax.hist(g[part==p],bins=np.linspace(0,1,21),alpha=.55,label=p)
    ax.legend(); return {'fusion_gates':fig}


def metadata_relationships(snapshot, limit=25):
    """Coverage and categorical association; exclude identity labels and administrative fields."""
    from pictoglyphml.experiments.observation_downstream import metadata
    from scipy.stats import chi2_contingency
    import pandas as pd
    rows=[metadata(r) for r in snapshot['records']]
    if not rows:return {},{}
    df=pd.DataFrame(rows); fields=list(df.columns)
    if not fields:return {},{}
    presence=df.notna().astype(int); assoc=pd.DataFrame(np.nan,index=fields,columns=fields); support=assoc.copy(); coverage=presence.T@presence
    for a in fields:
        for b in fields:
            pair=df[[a,b]].dropna() if a!=b else df[[a]].dropna(); n=len(pair);support.loc[a,b]=n
            if a==b:assoc.loc[a,b]=1 if n else np.nan;continue
            if n<20:continue
            x=pair[a].where(pair[a].isin(pair[a].value_counts().head(limit).index),'__other__'); y=pair[b].where(pair[b].isin(pair[b].value_counts().head(limit).index),'__other__'); tab=pd.crosstab(x,y)
            if min(tab.shape)<2:continue
            chi,_,_,_=chi2_contingency(tab,correction=False); phi=max(0,chi/n-(tab.shape[0]-1)*(tab.shape[1]-1)/(n-1)); k=tab.shape[1]-(tab.shape[1]-1)**2/(n-1); r=tab.shape[0]-(tab.shape[0]-1)**2/(n-1)
            if min(k,r)>1:assoc.loc[a,b]=np.sqrt(phi/(min(k,r)-1))
    figures={}
    for key,table,title,label in [('metadata_joint_coverage',coverage/len(df),'Joint usable metadata coverage','Share of observations'),('metadata_association',assoc,'Categorical association — bias-corrected Cramér’s V','Association (not causation)')]:
        fig,ax=chart(title,'Field','Field'); im=ax.imshow(table.to_numpy(dtype=float),vmin=0,vmax=1);ax.set_xticks(range(len(fields)),fields,rotation=45,ha='right');ax.set_yticks(range(len(fields)),fields);fig.colorbar(im,ax=ax,label=label);figures[key]=fig
    return figures,{'categorical_association':assoc,'pairwise_support':support,'joint_coverage_counts':coverage}


def numeric_diagnostics(frame,fields):
    """Use only explicitly selected continuous predictors, not category codes or arbitrary embedding axes."""
    import pandas as pd
    from scipy.stats import probplot
    from sklearn.linear_model import LinearRegression
    if not fields: return {},pd.DataFrame()
    df=frame[fields].apply(pd.to_numeric,errors='raise').replace([np.inf,-np.inf],np.nan); figs={}; complete=df.dropna()
    for key in fields:
        x=df[key].dropna().to_numpy();
        if len(x)<5 or np.std(x)==0:continue
        fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained');ax[0].hist(x,bins='auto',density=True,alpha=.7); grid=np.linspace(x.min(),x.max(),100); sd=x.std(ddof=1); ax[0].plot(grid,np.exp(-.5*((grid-x.mean())/sd)**2)/(sd*np.sqrt(2*np.pi)));ax[0].set_title(key+' — normal reference');probplot(x,dist='norm',plot=ax[1]);figs['numeric_'+key]=fig
    rows=[]
    if len(complete)>len(fields)+1 and len(fields)>1:
        for key in fields:
            x=complete.drop(columns=key);y=complete[key];r2=LinearRegression().fit(x,y).score(x,y) if y.std()>0 else np.nan;rows.append({'field':key,'complete_rows':len(complete),'VIF':1/(1-r2) if r2<1-1e-10 else np.inf if np.isfinite(r2) else np.nan})
    return figs,pd.DataFrame(rows)


def geometry_html(vectors,labels,output,ids=None,seed=2026,limit=3000):
    """Interactive 2D/3D, same deterministic sample across spaces if IDs/order are aligned."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import plotly.express as px
    import pandas as pd
    x=np.asarray(vectors,dtype=np.float32); labels=np.asarray(labels).astype(str)
    if len(x)<10 or x.ndim!=2 or x.shape[1]<3: return []
    if not np.isfinite(x).all() or len(x)!=len(labels):raise ValueError('Invalid geometry')
    ids=np.asarray(ids if ids is not None else np.arange(len(x))).astype(str); sample=np.sort(np.random.default_rng(seed).choice(len(x),min(limit,len(x)),replace=False));x=x[sample]; labels=labels[sample]; ids=ids[sample];pca=PCA(n_components=min(50,len(x),x.shape[1]),random_state=seed).fit_transform(x); out=Path(output);out.mkdir(parents=True,exist_ok=True); saved=[]
    for d in (2,3):
        coords={'pca':pca[:,:d],'tsne':TSNE(n_components=d,perplexity=min(30,max(2,(len(x)-1)//3)),init='pca',learning_rate='auto',random_state=seed).fit_transform(pca)}
        try:import umap
        except ImportError:print('UMAP unavailable; install umap-learn to generate it.')
        else:coords['umap']=legacy_umap(umap.UMAP, n_components=d,n_neighbors=min(15,len(x)-1),random_state=seed).fit_transform(x)
        for method,z in coords.items():
            df=pd.DataFrame(z,columns=['x','y','z'][:d]);df['label']=labels;df['observation_id']=ids; top=set(df.label.value_counts().head(15).index);df['display_label']=df.label.where(df.label.isin(top),'Other');args=dict(data_frame=df,x='x',y='y',color='display_label',hover_data=['observation_id','label'],title=f'{method.upper()} — {d}D, {len(x)} sampled observations');fig=px.scatter(**args) if d==2 else px.scatter_3d(**args,z='z');fig.update_layout(font={'size':14},title_font_size=22,legend_font_size=13);path=out/f'{method}-{d}d.html';fig.write_html(path,include_plotlyjs=True);saved.append(path)
    return saved
