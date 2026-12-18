from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize

from pictoglyphml.training.sequence.pilot import context_encoder, digest, load_release


def representations(rows, seed=17):
    development = [r for r in rows if r['partition'] in ('train','validation')]
    train = [r for r in development if r['partition'] == 'train']
    if len(train) < 5 or len(development) <= len(train):
        raise ValueError('Insufficient development data')
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1,3), lowercase=False, min_df=2, sublinear_tf=True)
    text = vectorizer.fit_transform([''.join(r['signs']) for r in train])
    dims = min(64, text.shape[0]-1, text.shape[1]-1)
    if dims < 2:
        raise ValueError('Insufficient linguistic dimensions')
    svd = TruncatedSVD(n_components=dims, random_state=seed).fit(text)
    linguistic = normalize(svd.transform(vectorizer.transform([''.join(r['signs']) for r in development])))
    encode, _ = context_encoder(train)
    metadata = normalize(np.asarray([encode(r) for r in development], dtype=float))
    combined = np.concatenate((linguistic, metadata), axis=1)/np.sqrt(2)
    return development, {'linguistic': linguistic, 'metadata': metadata, 'combined': combined}


def run(release, approval, output, limit=1500, seed=17, nonlinear=True):
    import plotly.express as px
    if output.exists() or limit < 5 or output.resolve().is_relative_to(release.parent.resolve()):
        raise ValueError('Fresh output outside release required')
    fingerprints = {'release_sha256': digest(release), 'approval_sha256': digest(approval)}
    rows, matrices = representations(load_release(release, approval), seed)
    selected = np.sort(np.random.default_rng(seed).choice(len(rows), min(limit,len(rows)), replace=False))
    records = []
    train_indices = [i for i,r in enumerate(rows) if r['partition']=='train']
    metadata = [{'id':rows[i]['id'], 'partition':rows[i]['partition'], 'region':rows[i]['context'].get('region') or '(missing)', 'material':rows[i]['context'].get('material') or '(missing)', 'date_start':rows[i]['context']['date_start'], 'date_end':rows[i]['context']['date_end'], 'length':len(rows[i]['signs'])} for i in selected]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.lire-geometry-',dir=output.parent) as temp:
        stage = Path(temp)/'geometry'
        stage.mkdir()
        umap_status = 'disabled'
        if nonlinear:
            try:
                import umap
            except ImportError:
                umap_status = 'unavailable'
                umap = None
            else:
                umap_status = 'completed'
        for name, matrix in matrices.items():
            pca = PCA(n_components=min(50, matrix.shape[1], len(train_indices)-1), random_state=seed).fit(matrix[train_indices])
            reduced = pca.transform(matrix[selected])
            maps = {'pca': reduced[:,:2]}
            if nonlinear:
                maps['tsne'] = TSNE(n_components=2, perplexity=min(30,(len(selected)-1)/3), init='pca', learning_rate='auto', random_state=seed).fit_transform(reduced)
                if umap is not None:
                    from pictoglyphml.analysis.umap_policy import legacy_umap
                    maps['umap'] = legacy_umap(umap.UMAP, n_components=2, n_neighbors=min(15,len(selected)-1), min_dist=.1, random_state=seed, n_jobs=1).fit_transform(reduced)
            for method, points in maps.items():
                if not np.isfinite(points).all():
                    raise ValueError('Nonfinite projection')
                data = [dict(row, x=float(point[0]), y=float(point[1])) for row,point in zip(metadata,points)]
                stem = f'{name}-{method}'
                with (stage/f'{stem}.csv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
                import pandas as pd
                fig = px.scatter(pd.DataFrame(data), x='x', y='y', color='region', symbol='partition', hover_data=['id','material','date_start','date_end','length'], title=f'{name.title()} representation — {method.upper()} (development only)')
                fig.update_traces(marker={'size':6,'opacity':.72})
                fig.write_html(stage/f'{stem}.html', include_plotlyjs=True, full_html=True)
                records.append(stem)
        if fingerprints != {'release_sha256': digest(release), 'approval_sha256': digest(approval)}:
            raise ValueError('Release changed')
        report = {**fingerprints,'implementation_sha256':digest(Path(__file__)),'seed':seed,'development_rows':len(rows),'sample_rows':len(selected),'dimensions':{k:v.shape[1] for k,v in matrices.items()},'projections':records,'umap_status':umap_status,'test_evaluated':False,'limitations':['TF-IDF/SVD text vectors, not learned neural or visual embeddings.','Training-only vector and PCA fitting. Nonlinear maps fitted jointly on sampled development points; descriptive only.','Equal L2-normalised block weighting for combined representation. Region/date/material clustering in metadata-containing vectors is partly by construction.','Separate projections have arbitrary axes; compare neighbourhoods, not coordinate distances across plots.']}
        (stage/'summary.json').write_text(json.dumps(report,indent=2))
        if output.exists():
            raise FileExistsError(output)
        os.rename(stage,output)
    return report


def main():
    p=argparse.ArgumentParser(description='Interactive development-only Latin representation comparison')
    for name in ('release','approval','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--limit',type=int,default=1500)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--pca-only',action='store_true')
    a=p.parse_args()
    print(json.dumps(run(a.release,a.approval,a.output,a.limit,a.seed,not a.pca_only),indent=2))


if __name__ == '__main__':
    main()
