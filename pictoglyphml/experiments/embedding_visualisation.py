"""Inspect numeric representations with PCA, t-SNE and optional UMAP."""
from pictoglyphml.analysis.umap_policy import legacy_umap

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
from sklearn.manifold import TSNE
from pictoglyphml.experiments import geometry_analysis as g

SEED = 17
LIMIT = 1500
MAX_BYTES = 100 * 1024 * 1024
NOTES = ['Exploratory projections only; distances in two dimensions are not a classification result.', 'Uniform deterministic sampling of up to 1500 rows; exact selected identities are exported. Rare categories may be absent from a sample.', 'PCA and nonlinear projections use Euclidean distances after centering and reducing to at most 50 principal components; no per-feature scaling is applied here.', 't-SNE and UMAP are fitted to the selected observations; their coordinates are not comparable across different runs or directly usable as a held-out evaluation.', 'Source-provided labels and partition claims remain unverified. No training or database import is approved.']


def read_vectors(data, fields, scope):
    """Parse finite, uniquely identified numeric observations."""
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
    names = reader.fieldnames or []
    if len(set(names)) != len(names) or not {'row_id','partition',*fields}.issubset(names):
        raise ValueError('Missing or duplicate vector columns')
    if not 2 <= len(fields) <= 1024:
        raise ValueError('Expected 2–1024 vector dimensions')
    rows, values, seen = [], [], set()
    for row in reader:
        key = row['row_id']
        if not key or key in seen or None in row or any(v is None for v in row.values()):
            raise ValueError('Duplicate, empty or malformed vector row')
        seen.add(key)
        if scope == 'train' and row['partition'] != 'train':
            raise ValueError('Training source contains non-training row')
        vector = [float(row[f]) for f in fields]
        if not np.isfinite(vector).all():
            raise ValueError('Non-finite vector')
        rows.append(dict(row_id=key,partition=row['partition'],label=row.get('label',row.get('difficulty','Unlabelled')),image_sha256=row.get('image_sha256','')))
        values.append(vector)
        if len(rows) > 50000:
            raise ValueError('Maximum 50000 rows; create a recorded subset first')
    if len(rows)<5:
        raise ValueError('Need at least five observations')
    return rows,np.asarray(values,dtype=float)


def prepare(vectors, output, model, scope):
    """Create a local source manifest for an explicitly supplied vector table."""
    path = Path(vectors).resolve(strict=True)
    if path.stat().st_size > MAX_BYTES or not model.strip() or scope not in ('train','descriptive'):
        raise ValueError('Invalid vector file, model identifier or scope')
    data = path.read_bytes()
    names = next(csv.reader(io.StringIO(data.decode('utf-8-sig'))))
    fields = sorted((f for f in names if re.fullmatch(r'v\d+',f)),key=lambda f:int(f[1:]))
    if fields != [f'v{i}' for i in range(len(fields))]:
        raise ValueError('Vector columns must be consecutive v0, v1, ...')
    rows, _ = read_vectors(data,fields,scope)
    with g.output_directory(output,(path,)) as directory:
        (directory/'vectors.csv').write_bytes(data)
        summary = dict(version='1.0.0',experiment='EXPLICIT_VECTOR_SOURCE',model=model,scope=scope,rows=len(rows),fields=fields,trainingDataApproved=False,databaseImportApproved=False,output_hashes={'vectors.csv':hashlib.sha256(data).hexdigest()},limitations=['Vector model and scope are user assertions; source images and model weights are not independently verified.'])
        (directory/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


def load_source(source):
    """Verify a manifested vector source or our own complete PCA score table."""
    source = Path(source).resolve()
    raw = (source/'summary.json').read_bytes()
    summary = json.loads(raw)
    if summary.get('version')!='1.0.0' or summary.get('trainingDataApproved') is not False or summary.get('databaseImportApproved') is not False:
        raise ValueError('Unsupported vector source or approval state')
    kind = summary.get('experiment')
    if kind=='MEH_PCA':
        name,scope,model = 'sign_scores.csv','train','MEH standardised geometric PCA scores (not visual embeddings)'
        fields = [f'PC{i+1}' for i in range(len(summary['details']['sign']['explained_variance']))]
    elif kind=='EXPLICIT_VECTOR_SOURCE':
        name,scope,model = 'vectors.csv',summary['scope'],summary['model']
        fields = summary['fields']
        if scope not in ('train','descriptive'):
            raise ValueError('Invalid source scope')
    else:
        raise ValueError('Unsupported source; prepare an explicit vector table or use PCA results')
    path = source/name
    if path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError('Invalid vector file or size')
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != summary['output_hashes'][name]:
        raise ValueError('Vector checksum mismatch')
    rows,values = read_vectors(data,fields,scope)
    expected = summary['details']['sign']['complete_rows'] if kind=='MEH_PCA' else summary['rows']
    if len(rows)!=expected:
        raise ValueError('Vector count mismatch')
    return rows,values,dict(summary_sha256=hashlib.sha256(raw).hexdigest(),vector_sha256=digest),model,scope


def project(values, limit=LIMIT, seed=SEED, use_umap=True):
    """Project a recorded sample, using a fixed seed for nonlinear algorithms."""
    if len(values)<5 or limit<5:
        raise ValueError('Need at least five observations')
    indices = np.sort(np.random.default_rng(seed).choice(len(values),min(len(values),limit),replace=False))
    selected = values[indices]
    centered = selected-selected.mean(axis=0)
    if not np.any(centered):
        raise ValueError('All vectors are identical')
    scores,_,_,_ = g.pca(centered)
    if scores.shape[1]<2:
        raise ValueError('Need two dimensions')
    reduced = scores[:,:min(50,scores.shape[1])]
    perplexity = min(30.0, max(2.0,(len(indices)-1)/3))
    maps = {'pca':scores[:,:2], 'tsne':TSNE(n_components=2,perplexity=perplexity,random_state=seed,init='pca',learning_rate='auto',max_iter=750,n_jobs=1).fit_transform(reduced)}
    status = 'DISABLED'
    if use_umap:
        try:
            import umap
        except ImportError:
            status = 'PACKAGE_UNAVAILABLE'
        else:
            maps['umap'] = legacy_umap(umap.UMAP, n_components=2,n_neighbors=min(15,len(indices)-1),min_dist=.1,metric='euclidean',random_state=seed,n_jobs=1).fit_transform(reduced)
            status = 'OK'
    return indices,maps,dict(seed=seed,sample_rows=len(indices),perplexity=perplexity,umap_status=status,pre_reduction_dimensions=reduced.shape[1],umap_neighbors=min(15,len(indices)-1),umap_min_dist=.1)


def run(source,output):
    """Export sample membership and labelled projections without training a model."""
    rows,values,hashes,model,scope = load_source(source)
    indices,maps,details = project(values)
    selected = [rows[i] for i in indices]
    notes = [*NOTES,f'Source: {model}',f'Scope: {scope}',f'UMAP: {details["umap_status"]}']
    with g.output_directory(output,(source,)) as directory:
        charts = g.FigureCollection(directory)
        for method,points in maps.items():
            if not np.isfinite(points).all():
                raise ValueError('Projection produced non-finite coordinates')
            g.write_csv(directory/f'{method}_coordinates.csv',[{**r,'x':float(p[0]),'y':float(p[1])} for r,p in zip(selected,points)],['row_id','partition','label','image_sha256','x','y'])
            counts = {label:sum(r['label']==label for r in selected) for label in set(r['label'] for r in selected)}
            top = sorted(counts,key=lambda x:(-counts[x],x))[:10]
            g.scatter_groups(charts,method,f'{method.upper()} projection',points,[r['label'] if r['label'] in top else 'Other labels' for r in selected],f'{method.upper()} 1',f'{method.upper()} 2','Top ten labels shown separately; others grouped. Coordinates are exploratory.')
        details.update(source_model=model,source_scope=scope,available_rows=len(rows),input_dimensions=values.shape[1])
        return g.finish(directory,charts,'REPRESENTATION_VISUALISATION',hashes,notes,details,__file__)


def main():
    """Run an existing source or prepare a new explicit vector source."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--source',type=Path)
    mode.add_argument('--vectors',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model')
    parser.add_argument('--scope',choices=('train','descriptive'))
    args = parser.parse_args()
    if args.vectors:
        if not args.model or not args.scope:
            parser.error('--vectors requires --model and --scope')
        result = prepare(args.vectors,args.output,args.model,args.scope)
    else:
        result = run(args.source,args.output)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
