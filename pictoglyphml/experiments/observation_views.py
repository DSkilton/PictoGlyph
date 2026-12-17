"""Interactive, offline 2D and 3D PCA, UMAP and t-SNE maps for sign and inscription representations."""
from pictoglyphml.analysis.umap_policy import legacy_umap

import argparse
import html
import json
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from . import research_common as c
from pictoglyphml.embeddings import observation_embeddings as e
from . import observation_features as f
from . import observations as o


def describe(meta):
    return '; '.join(f'{k}: {a.get("value", "")} [{a.get("status")}]' for k,a in meta.items()) or 'No contextual assertions recorded'


def project_points(sample, method, dimensions, seed):
    if min(sample.shape) < dimensions or len(sample) <= dimensions:
        raise ValueError(f'{method} {dimensions}D needs at least {dimensions + 1} records and {dimensions} features')
    if method == 'pca':
        model = PCA(n_components=dimensions, random_state=seed)
        points = model.fit_transform(sample)
        settings = {'explained_variance_ratio': model.explained_variance_ratio_.tolist()}
    elif method == 'umap':
        import umap
        neighbours = min(15, len(sample) - 1)
        if np.any(np.linalg.norm(sample, axis=1) == 0):
            raise ValueError('UMAP cosine distance requires nonzero vectors')
        settings = {'n_neighbors': neighbours, 'min_dist': .1, 'metric': 'cosine', 'init': 'random', 'version': umap.__version__}
        points = legacy_umap(umap.UMAP, n_components=dimensions, n_neighbors=neighbours, min_dist=.1, metric='cosine', init='random', random_state=seed, n_jobs=1).fit_transform(sample)
    elif method == 'tsne':
        from sklearn.manifold import TSNE
        import inspect
        perplexity = min(30.0, max(2.0, (len(sample) - 1) / 3))
        reduced_dim = min(50, sample.shape[1], len(sample) - 1)
        reduced = PCA(n_components=reduced_dim, random_state=seed).fit_transform(sample) if sample.shape[1] > reduced_dim else sample
        iteration_key = 'max_iter' if 'max_iter' in inspect.signature(TSNE).parameters else 'n_iter'
        settings = {'perplexity': perplexity, 'metric': 'euclidean', 'pre_reduction_dimensions': reduced.shape[1], 'iterations': 1000, 'init': 'pca'}
        points = TSNE(n_components=dimensions, perplexity=perplexity, metric='euclidean', init='pca', learning_rate='auto', random_state=seed, method='barnes_hut', n_jobs=1, **{iteration_key: 1000}).fit_transform(reduced)
    else:
        raise ValueError(f'Unknown method: {method}')
    if not np.isfinite(points).all():
        raise ValueError(f'{method} produced non-finite coordinates')
    return points, settings


def projection(output, name, matrix, records, seed, limit, method, color, dimensions='2'):
    import plotly.express as px
    import plotly.io as pio
    import sklearn
    import plotly

    x = np.asarray(matrix, dtype=np.float32)
    if x.ndim != 2 or len(x) < 3 or len(x) != len(records) or not np.isfinite(x).all():
        raise ValueError('Projection requires at least three finite vectors')
    if any(color not in r or 'id' not in r for r in records):
        raise ValueError(f'Unknown colour field or missing record ID: {color}')
    indices = np.sort(np.random.default_rng(seed).choice(len(x), min(len(x), limit), replace=False))
    sample = x[indices]
    if not np.any(sample - sample.mean(axis=0)):
        raise ValueError('All sampled vectors are identical; no meaningful projection')
    methods = ('pca', 'umap', 'tsne') if method == 'all' else (method,)
    dims = (2, 3) if str(dimensions) == 'both' else (int(dimensions),)
    if min(sample.shape) < max(dims) or len(sample) <= max(dims):
        raise ValueError('Too few sampled records or features for requested dimensions')
    norm = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    rows = []
    for start in range(0, len(indices), 64):
        batch = indices[start:start + 64]
        similarities = norm[batch] @ norm.T
        for i, sims in zip(batch, similarities):
            sims[i] = -np.inf
            neighbours = np.argsort(-sims, kind='stable')[:min(5, len(x) - 1)]
            row = {k: html.escape(str(v)) for k, v in records[i].items()}
            row['nearest'] = ' | '.join(f'{html.escape(str(records[k]["id"]))} ({sims[k]:.3f})' for k in neighbours)
            rows.append(row)
    frequent = {k for k, _ in Counter(r[color] for r in rows).most_common(15)}
    for row in rows:
        row['colour_group'] = row[color] if row[color] in frequent else 'Other (see hover)'
    outputs = []
    for algorithm in methods:
        for dim in dims:
            print(f'{name}: {algorithm.upper()} {dim}D, {len(sample)} points', flush=True)
            points, settings = project_points(sample, algorithm, dim, seed)
            axes = ('x', 'y', 'z')[:dim]
            plotted = [dict(row, **{axis: float(v) for axis, v in zip(axes, point)}) for row, point in zip(rows, points)]
            labels = {'colour_group': color, **{axis: f'{algorithm.upper()} {i + 1}' for i, axis in enumerate(axes)}}
            if algorithm == 'pca':
                labels.update({axis: f'PC{i + 1} ({settings["explained_variance_ratio"][i]:.1%})' for i, axis in enumerate(axes)})
            hover = [k for k in rows[0] if k not in ('id', 'colour_group')]
            plot = px.scatter if dim == 2 else px.scatter_3d
            fig = plot(plotted, **{axis: axis for axis in axes}, color='colour_group', hover_name='id', hover_data=hover, title=f'{name}: {algorithm.upper()} {dim}D (exploratory)', labels=labels)
            fig.update_layout(template='plotly_white', legend_title_text=color)
            fig.update_traces(marker={'size': 5 if dim == 2 else 3, 'opacity': .75})
            stem = name if len(methods) == len(dims) == 1 and dim == 2 else f'{name}_{algorithm}_{dim}d'
            pio.write_html(fig, output / f'{stem}.html', include_plotlyjs=True, full_html=True, auto_open=False)
            c.write_json(output / f'{stem}_sample.json', {'method': algorithm, 'dimensions': dim, 'seed': seed, 'settings': settings, 'versions': {'numpy': np.__version__, 'scikit_learn': sklearn.__version__, 'plotly': plotly.__version__}, 'selected_indices': indices.tolist(), 'records': plotted, 'source_count': len(x), 'nearest_neighbours': 'Cosine over the full supplied high-dimensional matrix; not projected distances', 'note': 'Descriptive only; no test rows; no accuracy or historical equivalence inferred'})
            outputs.append(f'{stem}.html')
    return outputs


def write_index(output):
    links = ''.join(f'<li><a href="{html.escape(p.name, quote=True)}">{html.escape(p.stem)}</a></li>' for p in sorted(output.glob('*.html')) if p.name != 'index.html')
    (output / 'index.html').write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>PictoGlyph projections</title><body><h1>PictoGlyph projections</h1><p>Exploratory projections; inspect original-space neighbours. Click a legend category to toggle it; drag a 3D plot to rotate. Test rows excluded.</p><ul>{links}</ul></body></html>', encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);src=p.add_mutually_exclusive_group(required=True);src.add_argument('--cache',type=Path);src.add_argument('--observations',type=Path)
    p.add_argument('--embeddings',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--method',choices=('pca','umap','tsne','all'),default='pca');p.add_argument('--dimensions',choices=('2','3','both'),default='2');p.add_argument('--limit',type=int,default=1500);p.add_argument('--seed',type=int,default=17);p.add_argument('--colour',default='label');p.add_argument('--metadata-weight',type=float,default=.25)
    a=p.parse_args()
    if a.limit < (4 if a.dimensions in ('3','both') else 3) or not 0<=a.metadata_weight<=1:p.error('Invalid projection settings')
    if a.method in ('umap','all'):
        try: import umap
        except ImportError as exc: p.error(f'UMAP unavailable: {exc}. Install umap-learn or select pca/tsne.')
    a.output.mkdir(parents=True,exist_ok=False)
    if a.cache:
        rows,vectors,info=c.mmm_source(a.cache);rows=[r for r in rows if r['partition']!='test'];x=np.stack([vectors[r['sha256']] for r in rows])
        rec=[{'id':r['sha256'],'label':r['gardiner_label'],'style':r['style'],'source':r['source_document'],'partition':r['partition'],'path':r.get('relative_path','')} for r in rows]
        if a.colour not in rec[0]:p.error('Unknown colour field')
        projection(a.output,'sign_visual',x,rec,a.seed,a.limit,a.method,a.colour,a.dimensions)
        c.write_json(a.output/'audit.json',{'profile':info,'class_counts':dict(Counter(r['gardiner_label'] for r in rows)),'style_counts':dict(Counter(r['style'] for r in rows)),'missing_style':sum(not c.present(r['style']) for r in rows),'note':'MMM has no historical metadata columns in its original manifest. Test rows excluded.'})
    else:
        if not a.embeddings:p.error('--observations requires --embeddings')
        obs,vectors,profile=e.load(a.embeddings,a.observations)
        train=[r for r in obs if r['partition']=='reference'];fit_scope='reference' if train else 'provisional descriptive only'
        if not train:train=[r for r in obs if r['partition']=='unassigned']
        if not train:raise ValueError('No reference or provisional observations for encoding')
        shared,individual=f.fit(train);visual=[];context=[];rec=[];sign_vectors=[];sign_records=[]
        for r in obs:
            x,m,s=f.arrays(r,vectors,shared,individual);visual.append(f.pooled(x));context.append(f.pooled(np.concatenate((m.mean(0),s))))
            for v,sign in zip(x,r['occurrences']):
                sign_vectors.append(v);sign_records.append({'id':sign['occurrence_id'],'label':sign['catalogue_code'] or 'Unknown','symbol_name':sign['symbol_name'] or 'Unknown','source':r['source_image']['dataset'],'partition':r['partition'],'material':str(f.value(r['metadata'],'material') or 'Unknown'),'period':str(f.value(r['metadata'],'period') or 'Unknown'),'region':str(f.value(r['metadata'],'region') or 'Unknown'),'metadata':describe(sign['metadata']),'observation_id':r['observation_id'],'source_image':r['source_image']['image_path'],'bbox':str(sign['bbox'])})
            rec.append({'id':r['observation_id'],'label':', '.join(str(v['catalogue_code'] or 'Unknown') for v in r['occurrences']),'source':r['source_image']['dataset'],'partition':r['partition'],'material':str(f.value(r['metadata'],'material') or 'Unknown'),'period':str(f.value(r['metadata'],'period') or 'Unknown'),'region':str(f.value(r['metadata'],'region') or 'Unknown'),'metadata':describe(r['metadata']),'sign_count':len(r['occurrences']),'source_image':r['source_image']['image_path'],'grouping_status':r['grouping_status']})
        if a.colour not in rec[0]:p.error('Unknown colour field')
        visual=np.stack(visual);context=np.stack(context);combined=np.concatenate((visual*np.sqrt(1-a.metadata_weight),context*np.sqrt(a.metadata_weight)),axis=1)
        if len(sign_vectors)>=3 and a.colour in sign_records[0]:
            projection(a.output,'observation_sign_visual',np.stack(sign_vectors),sign_records,a.seed,a.limit,a.method,a.colour,a.dimensions)
        projection(a.output,'observation_visual',visual,rec,a.seed,a.limit,a.method,a.colour,a.dimensions)
        projection(a.output,'observation_combined',combined,rec,a.seed,a.limit,a.method,a.colour,a.dimensions)
        c.write_json(a.output/'configuration.json',{'embedding_profile':profile,'metadata_fit_scope':fit_scope,'shared_metadata':shared.profile(),'individual_metadata':individual.profile(),'metadata_weight':a.metadata_weight,'note':'Combined map includes relative layout and selected recorded metadata; no learned model, weight is exploratory.'})

    write_index(a.output)
    print(f'Open {a.output / "index.html"}', flush=True)

if __name__=='__main__':main()
