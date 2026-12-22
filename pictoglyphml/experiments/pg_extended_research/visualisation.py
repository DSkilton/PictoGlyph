from __future__ import annotations

import numpy as np


def run(out,tr,ref,args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    from .common import csv_write,json_write
    ids=np.sort(np.random.default_rng(args.seed).choice(len(ref),min(args.visual_max,len(ref)),replace=False))
    x=ref[ids]
    if len(x)<4:
        raise ValueError('At least four samples required.')
    reduced=PCA(n_components=min(50,len(x),x.shape[1]),random_state=args.seed).fit_transform(x)
    methods={'pca':PCA(n_components=2,random_state=args.seed)}
    methods['tsne']=TSNE(n_components=2,perplexity=min(30,max(2,(len(x)-1)//3)),random_state=args.seed,init='pca',learning_rate='auto')
    skipped={}
    try:
        import umap
        methods['umap']=umap.UMAP(n_components=2,n_neighbors=min(15,len(x)-1),random_state=args.seed,n_jobs=1)
    except ImportError:
        skipped['umap']='optional umap-learn package not installed'
    rows=[tr[i] for i in ids]
    names=sorted({r.get('script') or r.get('collection') or 'unknown' for r in rows})
    colors=np.array([names.index(r.get('script') or r.get('collection') or 'unknown') for r in rows])
    for name,method in methods.items():
        z=method.fit_transform(reduced if name!='pca' else x)
        csv_write(out/f'{name}.csv',[dict(r,x=float(a),y=float(b)) for r,(a,b) in zip(rows,z)],['id','sha256','label','script','collection','group','x','y'])
        fig,ax=plt.subplots(figsize=(8,6));sc=ax.scatter(z[:,0],z[:,1],c=colors,cmap='tab20',s=8,alpha=.65)
        ax.set(title=f'{name.upper()} exploratory training projection')
        fig.tight_layout();fig.savefig(out/f'{name}.png',dpi=160);plt.close(fig)
    json_write(out/'visualisation.json',{'training_samples':len(x),'methods':list(methods),'skipped':skipped,'colour_categories':names,'note':'Independent low-dimensional axes are not comparable; clustering uses original vectors.'})
