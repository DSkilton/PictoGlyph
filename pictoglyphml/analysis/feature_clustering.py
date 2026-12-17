"""Investigate geometric feature clusters without assigning sign identities."""
from collections import Counter
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pictoglyphml.experiments import geometry_analysis as g

SEED = 17
CANDIDATES = (2,3,4,5,6)
DISPLAY_K = 4
NOTES = ['Training complete cases only; scaling matches PCA. K-means assumes Euclidean distance and favours compact clusters.', 'Compare fixed candidate counts 2–6 using inertia and silhouette on a deterministic sample of at most 1500 rows. These are descriptive criteria, not a validated optimal cluster count.', 'Display k=4 by design where available. Clusters are arbitrary numbered geometry groups, not sign identities or validated difficulty categories.', 'Repeated signs within images are not independent. No validation/test tuning, approval or automatic removal.']


def compare(z, candidates=CANDIDATES, seed=SEED, sample_limit=1500):
    """Fit candidate clusters and measure their descriptive separation."""
    sample = np.sort(np.random.default_rng(seed).choice(len(z), min(len(z),sample_limit), replace=False))
    distinct = len(np.unique(z,axis=0))
    models, rows = {}, []
    for k in candidates:
        if not 2 <= k < len(z) or k > distinct:
            rows.append(dict(k=k,inertia=None,silhouette=None,sample_rows=len(sample),clusters=0,status='INSUFFICIENT_DISTINCT_ROWS'))
            continue
        model = KMeans(n_clusters=k,random_state=seed,n_init=10,max_iter=300).fit(z)
        labels = model.labels_[sample]
        count = len(np.unique(labels))
        score = float(silhouette_score(z[sample],labels)) if 2 <= count < len(sample) else None
        models[k] = model
        rows.append(dict(k=k,inertia=float(model.inertia_),silhouette=score,sample_rows=len(sample),clusters=len(np.unique(model.labels_)),status='OK' if score is not None else 'SILHOUETTE_UNDEFINED'))
    return models, rows


def run(spatial, partitions, output):
    """Save cluster comparisons, memberships, centres and readable figures."""
    lines,groups,plan,hashes = g.load(spatial,partitions)
    details = {}
    with g.output_directory(output,(spatial,partitions)) as directory:
        charts = g.FigureCollection(directory)
        for level in ('sign','line'):
            rows,z,mask,fields,means,scales = g.training_matrix(lines,groups,plan,level)
            selected = [r for r,keep in zip(rows,mask) if keep]
            models, comparisons = compare(z)
            g.write_csv(directory/f'{level}_comparison.csv',comparisons,['k','inertia','silhouette','sample_rows','clusters','status'])
            valid = [r for r in comparisons if r['inertia'] is not None]
            if not valid:
                details[level] = {'status':'NO_VALID_CANDIDATES','training_rows':len(rows),'complete_rows':len(z)}
                continue
            charts.lines(f'{level}_inertia',f'{level.title()} cluster inertia',{'Inertia':([r['k'] for r in valid],[r['inertia'] for r in valid])},'Number of clusters','Within-cluster squared distance', 'Lower inertia is expected as k increases.')
            charts.lines(f'{level}_silhouette',f'{level.title()} silhouette comparison',{'Silhouette':([r['k'] for r in valid],[r['silhouette'] for r in valid])},'Number of clusters','Silhouette coefficient','Higher indicates separation on the sampled rows; no automatic choice of k.')
            k = DISPLAY_K if DISPLAY_K in models else min(models)
            model = models[k]
            centres = model.cluster_centers_
            labels = model.labels_
            ids = ['row_id','line_id','image_sha256','difficulty','partition']
            keys = [f'k_{n}' for n in models]
            g.write_csv(directory/f'{level}_assignments.csv',[{**g.identity(r,level),**{f'k_{n}':int(m.labels_[i]) for n,m in models.items()}} for i,r in enumerate(selected)],ids+keys)
            g.write_csv(directory/f'{level}_excluded.csv',[g.identity(r,level) for r,keep in zip(rows,mask) if not keep],ids)
            g.write_csv(directory/f'{level}_centres.csv',[dict(k=n,cluster=i,feature=f,standardised_centre=float(m.cluster_centers_[i,j]),original_scale_centre=float(m.cluster_centers_[i,j]*scales[j]+means[j])) for n,m in models.items() for i in range(n) for j,f in enumerate(fields)],['k','cluster','feature','standardised_centre','original_scale_centre'])
            counts = Counter((int(c),r['difficulty']) for c,r in zip(labels,selected))
            group_counts = [dict(cluster=i,rows=int(np.sum(labels==i)),image_groups=len({r['image_sha256'] for r,c in zip(selected,labels) if c==i})) for i in range(k)]
            g.write_csv(directory/f'{level}_display_cluster_counts.csv',group_counts,['cluster','rows','image_groups'])
            charts.bars(f'{level}_centres',f'{level.title()} cluster centres (k={k})',fields,{f'Cluster {i}':centres[i].tolist() for i in range(k)},'Standard deviations from mean','Centres show standardised geometry; not sign identities.',xlabel='Feature')
            charts.bars(f'{level}_difficulty',f'{level.title()} cluster difficulty counts (k={k})',[str(i) for i in range(k)],{d:[counts[i,d] for i in range(k)] for d in sorted({r['difficulty'] for r in selected})},'Rows','Existing difficulty labels, not ground truth.',stacked=True,xlabel='Cluster')
            scores,_,_,ratio = g.pca(z)
            if scores.shape[1]>=2:
                g.scatter_groups(charts,f'{level}_projection',f'{level.title()} cluster projection (k={k})',scores[:,:2],[f'Cluster {i}' for i in labels],f'PC1 ({ratio[0]:.1%})',f'PC2 ({ratio[1]:.1%})','Clustering uses all active standardised features; PCA is only the display projection.')
            details[level] = dict(training_rows=len(rows),complete_rows=len(z),display_k=k,comparisons=comparisons,display_cluster_counts=group_counts,features=fields)
        return g.finish(directory,charts,'MEH_FEATURE_CLUSTERING',hashes,NOTES,details,__file__)


if __name__ == '__main__':
    g.cli(run,__doc__)
