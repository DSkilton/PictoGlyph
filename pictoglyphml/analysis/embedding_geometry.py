from __future__ import annotations

from pictoglyphml.analysis.umap_policy import legacy_umap

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pictoglyphml.training.p0_experiments import MODELS, digest, read_csv, read_json


def sample_validation(rows, per_class, seed):
    if per_class < 1:
        raise ValueError('Positive sample cap required')
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        if row['id'] in seen:
            raise ValueError('Duplicate manifest ID')
        seen.add(row['id'])
        if row['partition'] == 'validation':
            groups[row['label']].append(row['id'])
    rng = np.random.default_rng(seed)
    selected = []
    for label, ids in sorted(groups.items()):
        ids = sorted(ids)
        selected.extend((str(i), label) for i in rng.choice(ids, min(per_class, len(ids)), replace=False))
    if len(selected) < 6:
        raise ValueError('At least six validation samples required')
    return selected


def load_vectors(path, key, selected, development_ids):
    with np.load(path, allow_pickle=False) as z:
        ids = z['ids'].astype(str).tolist()
        vectors = z[key]
        if len(ids) != len(set(ids)) or set(ids) != development_ids or vectors.ndim != 2 or len(ids) != len(vectors):
            raise ValueError(f'Invalid development vectors: {path}')
        index = {identifier: i for i, identifier in enumerate(ids)}
        sample = vectors[[index[identifier] for identifier, _ in selected]].astype(np.float64)
    norms = np.linalg.norm(sample, axis=1, keepdims=True)
    if not np.isfinite(sample).all() or np.any(norms == 0):
        raise ValueError('Invalid sampled vectors')
    return sample / norms


def project(vectors, method, dimensions, seed):
    if method == 'pca':
        from sklearn.decomposition import PCA
        model = PCA(n_components=dimensions, random_state=seed)
        result = model.fit_transform(vectors)
        return result, {'explained_variance_ratio': model.explained_variance_ratio_.tolist()}
    if method == 'umap':
        from umap import UMAP
        model = legacy_umap(UMAP, n_components=dimensions, n_neighbors=min(15, len(vectors)-1), metric='cosine', random_state=seed, n_jobs=1, init='random')
        return model.fit_transform(vectors), {}
    if method == 'tsne':
        from sklearn.manifold import TSNE
        model = TSNE(n_components=dimensions, perplexity=min(30., (len(vectors)-1)/3), init='pca', learning_rate='auto', random_state=seed, n_jobs=1)
        return model.fit_transform(vectors), {}
    raise ValueError(f'Unknown projection: {method}')


def write_plot(path, coords, selected, title):
    import plotly.express as px
    import pandas as pd
    frame = pd.DataFrame(coords, columns=['x','y','z'][:coords.shape[1]])
    frame['id'] = [i for i, _ in selected]
    frame['label'] = [label for _, label in selected]
    plot = px.scatter_3d(frame, x='x', y='y', z='z', color='label', hover_data=['id'], title=title) if coords.shape[1] == 3 else px.scatter(frame, x='x', y='y', color='label', hover_data=['id'], title=title)
    plot.update_traces(marker={'size': 4, 'opacity': .75})
    plot.write_html(path, include_plotlyjs=True)


def run(root, output, per_class=40, seed=17, methods=('pca','umap','tsne')):
    from threadpoolctl import threadpool_limits
    import importlib.metadata as metadata
    manifest = root / 'releases/modern-v1-approved/manifest.csv'
    sha = digest(manifest)
    rows = read_csv(manifest)
    selected = sample_validation(rows, per_class, seed)
    development_ids = {row['id'] for row in rows if row['partition'] in ('train','validation')}
    if output.exists():
        raise ValueError('Output must be a new directory')
    datasets = {}
    for name in MODELS:
        directory = root / 'checkpoints' / name
        config = read_json(directory / 'configuration.json')
        status = read_json(directory / 'status.json')
        if config['release_sha256'] != sha or status['test_evaluated'] is not False or status['status'] not in ('COMPLETED','EARLY_STOPPED'):
            raise ValueError(f'Invalid run scope: {name}')
        path = directory / ('validation_embeddings.npz' if name == MODELS[0] else 'development_embeddings.npz')
        checkpoint_sha = digest(directory / 'best.pt')
        vector_sha = digest(path)
        if name == MODELS[0]:
            evidence = read_json(directory / f'validation-epoch-{status["epochs_completed"]}' / 'metrics.json')
            if evidence['checkpoint_sha256'] != checkpoint_sha or evidence['vectors_sha256'] != vector_sha or evidence['manifest_sha256'] != sha:
                raise ValueError('Original vector provenance mismatch')
        elif status['checkpoint_sha256'] != checkpoint_sha:
            raise ValueError(f'Checkpoint provenance mismatch: {name}')
        vectors = load_vectors(path, 'vectors' if name == MODELS[0] else 'identity', selected, development_ids)
        datasets[name] = (vectors, checkpoint_sha, vector_sha)
    output.mkdir(parents=True, exist_ok=False)
    versions = {}
    for package in ('numpy','scikit-learn','umap-learn','plotly','pandas'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    report = {'manifest_sha256':sha, 'partition':'validation', 'seed':seed, 'per_class_cap':per_class, 'samples':[{'id':i,'label':l} for i,l in selected], 'versions':versions, 'models':{}, 'limitations':['Descriptive projections on identical validation samples; separate fitted coordinates are not directly comparable.', 'No pretraining or matched SigLIP2 vectors included; no test data read.', 'Specialist vector hash recorded now; original export did not record its hash in status.']}
    with threadpool_limits(limits=2):
        for name, (vectors, checkpoint_sha, vector_sha) in datasets.items():
            model = {'checkpoint_sha256':checkpoint_sha,'vectors_sha256':vector_sha,'dimensions':vectors.shape[1],'projections':{}}
            report['models'][name] = model
            for method in methods:
                for dims in (2,3):
                    key = f'{method}-{dims}d'
                    if method == 'umap' and versions['umap-learn'] is None:
                        model['projections'][key] = {'status':'SKIPPED_MISSING_UMAP'}
                        continue
                    print(f'{name}: {key}', flush=True)
                    coords, details = project(vectors, method, dims, seed)
                    target = output / f'{name}-{key}.html'
                    write_plot(target, coords, selected, f'{name} — {key} (validation)')
                    model['projections'][key] = {'status':'COMPLETE','file':target.name, **details}
    (output/'geometry-report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(f'Geometry report: {output}', flush=True)


def main():
    p = argparse.ArgumentParser(description='CPU-only interactive geometry of saved development embeddings')
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--per-class', type=int, default=40)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--methods', nargs='+', choices=('pca','umap','tsne'), default=('pca','umap','tsne'))
    args = p.parse_args()
    run(args.root.resolve(strict=True), args.output.resolve(), args.per_class, args.seed, args.methods)


if __name__ == '__main__':
    main()
