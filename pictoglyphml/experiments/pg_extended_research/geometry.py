from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection, johnson_lindenstrauss_min_dim
from sklearn.cluster import MiniBatchKMeans, KMeans, DBSCAN
from sklearn.metrics import silhouette_samples, adjusted_rand_score, normalized_mutual_info_score

from .common import csv_write, json_write, normalise, safe_image, sampled


def pairwise_ranking(ref, query, k=10, chunk=128):
    k = min(k, len(ref))
    scores = []
    for start in range(0, len(query), chunk):
        sim = query[start:start + chunk] @ ref.T
        scores.append(np.argsort(-sim, axis=1, kind='stable')[:, :k])
    return np.concatenate(scores)


def retrieval(ref, query, tr, va, k=10, chunk=128):
    labels = np.array([r['label'] for r in tr])
    supported, rank = [], []
    for start in range(0, len(query), chunk):
        order = np.argsort(-(query[start:start+chunk] @ ref.T), axis=1, kind='stable')
        for q, ordered in zip(va[start:start+chunk], order):
            label = q['label']
            hit = np.flatnonzero(labels[ordered] == label) if label else np.array([])
            supported.append(bool(len(hit)))
            rank.append(int(hit[0])+1 if len(hit) else 0)
    r = np.array(rank)
    return {'queries': len(r), 'supported': sum(supported), 'top1': float(np.mean(r == 1)), 'top5': float(np.mean((r > 0) & (r <= 5))), 'top10': float(np.mean((r > 0) & (r <= k))), 'mrr': float(np.mean(np.divide(1., r, out=np.zeros(len(r)), where=r > 0)))}


def compare_geometry(ref, query, ref2, query2, base, seed):
    ranked = pairwise_ranking(ref2, query2, k=base.shape[1])
    overlap = float(np.mean([len(set(a).intersection(b)) / len(a) for a,b in zip(base,ranked)]))
    rng = np.random.default_rng(seed)
    ii = rng.integers(0,len(ref),min(10000,len(ref)*len(query)))
    jj = rng.integers(0,len(query),len(ii))
    d = np.sum((ref[ii] - query[jj])**2, axis=1)
    d2 = np.sum((ref2[ii] - query2[jj])**2, axis=1)
    keep = d > 1e-9
    distortion = np.abs(d2[keep]/d[keep]-1)
    rho = spearmanr(d[keep],d2[keep]).statistic if keep.sum()>1 else np.nan
    return {'top_k_overlap': overlap, 'distance_rank_spearman': float(rho) if np.isfinite(rho) else None, 'median_relative_squared_distance_distortion': float(np.median(distortion)) if len(distortion) else None, 'p95_relative_squared_distance_distortion': float(np.quantile(distortion,.95)) if len(distortion) else None}


def projectors(d, n, dims, seed):
    for dim in sorted(set(dims), reverse=True):
        if 1 < dim < d:
            if dim <= n:
                yield 'pca', dim, PCA(n_components=dim, random_state=seed, svd_solver='randomized')
            yield 'gaussian', dim, GaussianRandomProjection(n_components=dim, random_state=seed)
            yield 'sparse', dim, SparseRandomProjection(n_components=dim, random_state=seed, dense_output=True)


def projections(out, tr, va, ref, query, args):
    n, d = len(ref)+len(query), ref.shape[1]
    base = pairwise_ranking(ref, query)
    results = [{'method':'original','dimension':d, **retrieval(ref,query,tr,va),'top_k_overlap':1.0,'distance_rank_spearman':1.0,'median_relative_squared_distance_distortion':0.0,'p95_relative_squared_distance_distortion':0.0}]
    jl = {str(e): {'formula_ceiling': math.ceil(4*math.log(n)/(e**2/2-e**3/3)), 'sklearn': int(johnson_lindenstrauss_min_dim(n_samples=n,eps=e))} for e in (.1,.3,.5,.7)}
    for method, dim, transform in projectors(d,len(ref),args.dimensions,args.seed):
        t = time.perf_counter()
        a = np.asarray(transform.fit_transform(ref),dtype=np.float32)
        b = np.asarray(transform.transform(query),dtype=np.float32)
        geometric = compare_geometry(ref,query,a,b,base,args.seed) if method != 'pca' else None
        if geometric is not None:
            geometric.pop('top_k_overlap')
        a,b = normalise(a),normalise(b)
        scores = compare_geometry(ref,query,a,b,base,args.seed)
        results.append({'method':method,'dimension':dim,'seconds':time.perf_counter()-t,'unnormalised_random_projection_geometry':geometric,**scores,**retrieval(a,b,tr,va)})
    json_write(out/'projection_metrics.json',{'jl':jl,'n':n,'note':'JL applies to random projections before renormalisation, not PCA or exact rank order. Retrieval uses cosine-normalised vectors.', 'results':results})
    csv_write(out/'projection_metrics.csv', results, sorted({k for r in results for k in r if k != 'unnormalised_random_projection_geometry'}))
    return results


def sample_silhouette(ref, labels, limit, seed):
    valid = np.flatnonzero(labels >= 0)
    if len(valid)>limit:
        valid = np.sort(np.random.default_rng(seed).choice(valid,limit,replace=False))
    local = labels[valid]
    if len(set(local)) < 2 or len(set(local)) >= len(local):
        return valid, None
    return valid, silhouette_samples(ref[valid],local,metric='euclidean')


def cluster_metrics(rows, ref, labels, limit, seed):
    idx, sil = sample_silhouette(ref,labels,limit,seed)
    stats = {'clusters':len(set(labels)-{-1}), 'noise_count':int(np.count_nonzero(labels==-1)), 'noise_fraction':float(np.mean(labels==-1)), 'silhouette_sample':len(idx), 'silhouette_mean':float(np.mean(sil)) if sil is not None else None}
    for field in ('label','script','collection','source','material','region'):
        chosen = [i for i,r in enumerate(rows) if labels[i]>=0 and r.get(field)]
        if len(chosen)>1 and len({rows[i][field] for i in chosen})>1:
            stats[field+'_ari'] = float(adjusted_rand_score([rows[i][field] for i in chosen],labels[chosen]))
            stats[field+'_nmi'] = float(normalized_mutual_info_score([rows[i][field] for i in chosen],labels[chosen]))
            stats[field+'_coverage'] = len(chosen)
    return stats,idx,sil


def representatives(ref, labels, per_cluster=3, max_total=500):
    result = []
    clusters = sorted(set(labels)-{-1})
    for c in clusters:
        ids = np.flatnonzero(labels==c)
        center = ref[ids].mean(axis=0)
        d = np.sum((ref[ids]-center)**2,axis=1)
        order = ids[np.argsort(d,kind='stable')]
        for i in order[:max(1,per_cluster-1)]:
            result.append((int(i),int(c),'centroid_near'))
        if per_cluster > 1 and len(order) > per_cluster-1:
            result.append((int(order[-1]),int(c),'peripheral'))
    noise = np.flatnonzero(labels==-1)
    result.extend((int(i),-1,'noise') for i in noise[:min(20,len(noise))])
    return result[:max_total]


def plots(out, ref, labels, idx, sil, seed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    view = PCA(n_components=2,random_state=seed).fit_transform(ref)
    fig,ax = plt.subplots(figsize=(9,6))
    ax.scatter(view[:,0],view[:,1],c=labels,cmap='tab20',s=6,alpha=.65)
    ax.set(title='PCA view of training-space clusters',xlabel='PC 1',ylabel='PC 2')
    fig.tight_layout();fig.savefig(out/'cluster_pca.png',dpi=160);plt.close(fig)
    if sil is not None:
        fig,ax = plt.subplots(figsize=(9,6)); offset=0
        for label in sorted(set(labels[idx])):
            values = np.sort(sil[labels[idx]==label])
            ax.fill_betweenx(np.arange(offset,offset+len(values)),0,values,alpha=.75)
            offset += len(values)+5
        ax.axvline(np.mean(sil),linestyle='--',color='red')
        ax.set(xlim=(-1,1),xlabel='Silhouette coefficient',ylabel='Training observations',title='Silhouette samples (noise excluded)')
        fig.tight_layout();fig.savefig(out/'silhouette.png',dpi=160);plt.close(fig)


def contact_sheets(out, rows, reps, root):
    if root is None:
        return
    from PIL import Image,ImageOps,ImageDraw
    for offset in range(0,len(reps),48):
        page = Image.new('RGB',(8*160,6*132),'white')
        draw = ImageDraw.Draw(page)
        for j,(i,c,role) in enumerate(reps[offset:offset+48]):
            row=rows[i]; x,y=(j%8)*160,(j//8)*132
            try:
                p=safe_image(root,row)
                with Image.open(p) as im:
                    if im.width*im.height>25_000_000:
                        raise ValueError('Image pixel limit.')
                    thumb=ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'),(148,97))
                    page.paste(thumb,(x+(160-thumb.width)//2,y))
            except (OSError,ValueError):
                draw.text((x+4,y+10),'Image unavailable / invalid',fill='black')
            draw.text((x+4,y+99),f'C{c} {role}',fill='black')
            draw.text((x+4,y+114),str(row['id'])[:24],fill='black')
        page.save(out/f'representatives-{offset//48+1:03}.png')


def clusters(out,tr,ref,args):
    choices=[]
    if 'kmeans' in args.cluster_methods:
        for k in args.clusters:
            if 2<=k<len(ref):
                choices.append((f'kmeans-{k}',MiniBatchKMeans(n_clusters=k,init='k-means++',n_init=5,batch_size=min(4096,len(ref)),random_state=args.seed)))
    if 'full-kmeans' in args.cluster_methods:
        if len(ref)>args.dbscan_max:
            raise ValueError('Full K-means comparison requires --max-train at or below --dbscan-max.')
        for k in args.clusters:
            if 2<=k<len(ref):
                choices.append((f'full-kmeans-{k}',KMeans(n_clusters=k,init='k-means++',n_init=5,random_state=args.seed)))
    if 'dbscan' in args.cluster_methods:
        if len(ref)>args.dbscan_max:
            ids=np.sort(np.random.default_rng(args.seed).choice(len(ref),args.dbscan_max,replace=False))
        else:
            ids=np.arange(len(ref))
        for eps in args.eps:
            choices.append((f'dbscan-{eps:g}',DBSCAN(eps=eps,min_samples=args.min_samples,n_jobs=args.cpu_threads)))
    all_metrics=[]
    for name,est in choices:
        subset=ids if name.startswith('dbscan') else np.arange(len(ref))
        x=ref[subset]; rows=[tr[i] for i in subset]
        p=out/name;p.mkdir()
        t=time.perf_counter();labels=est.fit_predict(x)
        stats,idx,sil=cluster_metrics(rows,x,labels,args.silhouette_max,args.seed)
        stats.update(method=name,seconds=time.perf_counter()-t,observations=len(rows))
        json_write(p/'metrics.json',stats);all_metrics.append(stats)
        csv_write(p/'assignments.csv',[dict(r,cluster=int(c)) for r,c in zip(rows,labels)],['id','sha256','group','cluster','label','script','collection','source','material','region'])
        if sil is not None:
            csv_write(p/'silhouette_samples.csv',[{'id':rows[i]['id'],'cluster':int(labels[i]),'silhouette':float(s)} for i,s in zip(idx,sil)],['id','cluster','silhouette'])
        reps=representatives(x,labels,args.representatives,args.max_representatives)
        entries=[dict(rows[i],cluster=c,selection_role=role,decision='',reviewed_label='',reviewer='',evidence='',training_approved=False) for i,c,role in reps]
        csv_write(p/'review_candidates.csv',entries,['id','sha256','group','cluster','selection_role','decision','reviewed_label','reviewer','evidence','training_approved'])
        plots(p,x,labels,idx,sil,args.seed)
        contact_sheets(p,rows,reps,args.image_root)
    json_write(out/'cluster_metrics.json',all_metrics)
    return all_metrics
