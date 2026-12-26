"""Out-of-core coordinate export from a quiescent exploratory embedding queue or learned NPZ.
PCA fits every row. UMAP fits landmarks and transforms all rows. t-SNE is landmark-only.
"""
from __future__ import annotations
import argparse, hashlib, json, sqlite3
from contextlib import closing
from pathlib import Path
import numpy as np


def digest(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False))


def freeze_input(source, out, limit=None):
    source=Path(source).resolve(strict=True); out=Path(out)
    index=sqlite3.connect(out/'points.sqlite3')
    try:
        index.execute('CREATE TABLE points (i INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, collection TEXT NOT NULL, label TEXT NOT NULL, metadata TEXT NOT NULL)')
        if source.suffix=='.npz':
            with np.load(source,allow_pickle=False) as z:
                vectors=z['embedding']; ids=z['observation_ids'].astype(str); labels=z['labels'].astype(str); parts=z['partition'].astype(str); contexts=z['context_json'].astype(str) if 'context_json' in z else None
                if contexts is not None and len(contexts)!=len(ids):raise ValueError('Context metadata is not aligned')
                if len(vectors)!=len(ids) or len(ids)!=len(labels) or len(ids)!=len(parts) or not set(parts)<= {'reference','validation'}: raise ValueError('Use aligned development embeddings only; test remains sealed')
                order=np.argsort(ids); order=order[:limit]; n=len(order); d=vectors.shape[1]
                if n<4: raise ValueError('Need at least four rows')
                x=np.lib.format.open_memmap(out/'vectors.npy',mode='w+',dtype='float32',shape=(n,d))
                for start in range(0,n,4096):
                    ix=order[start:start+4096]; batch=vectors[ix]; validate(batch,d); x[start:start+len(ix)]=batch
                    index.executemany('INSERT INTO points VALUES (?,?,?,?,?)',[(start+j,ids[i],parts[i],labels[i],json.dumps({'observation_id':ids[i],'partition':parts[i],'label':labels[i],'context':json.loads(contexts[i]) if contexts is not None else {}})) for j,i in enumerate(ix)])
            protocol={'source_type':'learned_development_npz','source_sha256':digest(source)}
        else:
            with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True,timeout=15)) as db:
                db.execute('PRAGMA query_only=ON'); db.execute('BEGIN'); count=db.execute('SELECT COUNT(*) FROM records').fetchone()[0]; n=min(count,limit) if limit else count; d=768
                if n<4: raise ValueError('Need at least four rows')
                protocol={'source_type':'exploratory_queue','queue_protocol':json.loads(db.execute('SELECT value FROM config WHERE id=1').fetchone()[0]),'available_rows':count,'training_approved':False}
                x=np.lib.format.open_memmap(out/'vectors.npy',mode='w+',dtype='float32',shape=(n,d)); cursor=db.execute('SELECT sha, metadata, vector FROM records ORDER BY sha LIMIT ?', (n,)); start=0
                while rows:=cursor.fetchmany(4096):
                    batch=[]; meta=[]
                    for j,(sha,raw,blob) in enumerate(rows):
                        r=json.loads(raw); v=np.frombuffer(blob,dtype='<f4')
                        if r['image_sha256']!=sha: raise ValueError('Queue checksum metadata mismatch')
                        label=label_hint(r); batch.append(v); meta.append((start+j,sha,str(r.get('collection','unknown')),label,raw))
                    b=np.stack(batch);validate(b,d);x[start:start+len(rows)]=b;index.executemany('INSERT INTO points VALUES (?,?,?,?,?)',meta);start+=len(rows)
                if start!=n: raise ValueError('Snapshot size changed')
                db.rollback()
        index.commit();x.flush();return x,protocol
    finally: index.close()


def label_hint(r):
    m=r.get('source_row_metadata') or {}
    for field in ('source_class','class','label','character','sign_label','unicode_base','gardiner_label'):
        v=m.get(field)
        if isinstance(v,(str,int)) and str(v).strip(): return str(v)
    # Devanagari path folder names are explicitly hints, never verified labels.
    if r.get('collection')=='devanagari-uci':
        from pathlib import PurePosixPath
        parts=PurePosixPath(str(r.get('archive_member_or_row',''))).parts
        for part in reversed(parts[:-1]):
            if part.casefold().startswith(('character_', 'digit_')):return 'path hint: '+part
    return '(unknown)'


def validate(x,d):
    if x.ndim!=2 or x.shape[1]!=d or not np.isfinite(x).all(): raise ValueError('Invalid vectors')


def batches(x, batch):
    for i in range(0,len(x),batch): yield i,np.array(x[i:i+batch],dtype=np.float32,copy=True)


def fit_pca(x,out,device='cuda:0',batch=8192,components=50):
    import torch
    if device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; use explicit --device cpu only if intended')
    n,d=x.shape; k=min(components,n-1,d)
    if k<3: raise ValueError('Need at least three PCA components')
    mean=np.zeros(d,np.float64)
    for _,b in batches(x,batch): mean+=b.sum(axis=0,dtype=np.float64)
    mean/=n; cov=np.zeros((d,d),np.float64); mu=torch.tensor(mean,dtype=torch.float32,device=device)
    # Bounded GPU matrix multiplication; accumulate centered cross-products in float64 on host.
    for _,b in batches(x,batch):
        a=torch.as_tensor(b,device=device)-mu; cov+=(a.T@a).cpu().numpy().astype(np.float64)
    vals,vecs=np.linalg.eigh(cov/(n-1)); order=np.argsort(vals)[::-1]; vals=vals[order].clip(0); axes=vecs[:,order[:k]].astype(np.float32)
    if not vals.sum()>0: raise ValueError('No variance')
    proj=np.lib.format.open_memmap(Path(out)/'pca_features.npy',mode='w+',dtype='float32',shape=(n,k)); basis=torch.tensor(axes,device=device)
    for i,b in batches(x,batch): proj[i:i+len(b)]=((torch.as_tensor(b,device=device)-mu)@basis).cpu().numpy()
    proj.flush(); np.savez(Path(out)/'pca_model.npz',mean=mean,components=axes,explained_variance=vals,explained_variance_ratio=vals/vals.sum()); np.save(Path(out)/'pca.npy',np.asarray(proj[:,:3]));return proj,vals/vals.sum()


def landmark_indices(n, maximum, seed):
    return np.sort(np.random.default_rng(seed).choice(n,min(n,maximum),replace=False))


def nonlinear(proj,out,method,landmarks,seed,batch,device):
    import cupy as cp
    if not device.startswith('cuda'): raise ValueError('Nonlinear backend is explicitly GPU-only')
    import cuml
    ids=landmark_indices(len(proj),landmarks,seed)
    if len(ids)<10: raise ValueError('Need at least ten landmarks')
    data=cp.asarray(np.array(proj[ids],dtype=np.float32)); meta={'backend':'cuML','version':cuml.__version__,'landmarks':len(ids),'input':'PCA features','seed':seed}
    if method=='umap':
        from cuml.manifold import UMAP
        model=UMAP(n_components=3,n_neighbors=min(15,len(ids)-1),min_dist=.1,metric='euclidean',random_state=seed,output_type='cupy'); fitted=cp.asnumpy(model.fit_transform(data)); coords=np.lib.format.open_memmap(Path(out)/'umap.npy',mode='w+',dtype='float32',shape=(len(proj),3))
        for i,b in batches(proj,batch): coords[i:i+len(b)]=cp.asnumpy(model.transform(cp.asarray(b)))
        coords[ids]=fitted;coords.flush();meta.update(rows=len(proj),scope='landmark fit + out-of-sample transform',n_neighbors=min(15,len(ids)-1),min_dist=.1)
    else:
        from cuml.manifold import TSNE
        perplexity=min(30.,(len(ids)-1)/3); model=TSNE(n_components=2,perplexity=perplexity,random_state=seed,output_type='cupy'); coordinates=cp.asnumpy(model.fit_transform(data));np.save(Path(out)/'tsne.npy',coordinates);np.save(Path(out)/'tsne_indices.npy',ids);meta.update(rows=len(ids),scope='landmarks only, no out-of-sample transform',perplexity=perplexity)
    np.save(Path(out)/f'{method}_landmarks.npy',ids);return meta


def run(source,output,device='cuda:0',batch=8192,methods=('pca',),landmarks=50000,limit=None,seed=2026):
    if batch<1 or landmarks<10 or (limit is not None and limit<4): raise ValueError('Invalid batch, landmark or limit')
    if device not in ('cuda:0','cpu') or not methods or not set(methods)<= {'pca','umap','tsne'}: raise ValueError('Invalid device or methods')
    import torch
    if device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    if any(m!='pca' for m in methods):
        if not device.startswith('cuda'): raise ValueError('cuML requires CUDA')
        import cuml, cupy
    out=Path(output);out.mkdir(parents=True,exist_ok=False);x,protocol=freeze_input(source,out,limit); n,d=x.shape;proj,ratio=fit_pca(x,out,device,batch); del x
    result={'status':'GEOMETRY_COMPLETE','source':str(Path(source).resolve()),'input':protocol,'rows':n,'dimensions':d,'device':device,'seed':seed,'batch':batch,'pca':{'rows':n,'scope':'all exported rows','explained_variance_first_3':ratio[:3].tolist()},'notes':['Queue labels are unverified source hints, not verified identities. Geometry is not a training approval. PCA uses centered float32 batched cross-products and float64 host accumulation.']}
    if Path(source).suffix=='.npz':
        with np.load(source,allow_pickle=False) as data:
            if {'prototype_embedding','prototype_labels','prototype_support'}<=set(data.files):
                vectors=data['prototype_embedding']; labels=data['prototype_labels']; support=data['prototype_support']; validate(vectors,d)
                if len(vectors)!=len(labels) or len(labels)!=len(support):raise ValueError('Prototype metadata mismatch')
                with np.load(out/'pca_model.npz',allow_pickle=False) as model:coords=(vectors-model['mean'])@model['components'][:,:3]
                np.savez_compressed(out/'pca_prototypes.npz',coordinates=coords,labels=labels,support=support)
                result['pca']['prototypes']=len(labels)
    for method in methods:
        if method!='pca': result[method]=nonlinear(proj,out,method,landmarks,seed,min(batch,4096),device)
    for method in ('pca','umap','tsne'):
        p=out/f'{method}.npy'
        if p.exists():
            coordinates=np.load(p,mmap_mode='r');
            if not np.isfinite(coordinates).all(): raise ValueError('Nonfinite coordinates')
    del proj
    # Preserve model, coordinates and provenance, not another permanent copy of all high-dimensional vectors.
    (out/'vectors.npy').unlink();(out/'pca_features.npy').unlink()
    result['files']={p.name:digest(p) for p in out.iterdir() if p.is_file()};write_json(out/'summary.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda:0'],default='cuda:0');p.add_argument('--batch',type=int,default=8192);p.add_argument('--methods',nargs='+',choices=['pca','umap','tsne'],default=['pca']);p.add_argument('--landmarks',type=int,default=50000);p.add_argument('--limit',type=int);p.add_argument('--seed',type=int,default=2026);a=p.parse_args();print(json.dumps(run(a.source,a.output,a.device,a.batch,a.methods,a.landmarks,a.limit,a.seed),indent=2))
if __name__=='__main__':main()
