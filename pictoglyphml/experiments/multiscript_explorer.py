"""Offline exploratory projections of compatible, frozen multiscript image embeddings."""
from __future__ import annotations

from pictoglyphml.embeddings.validation import valid_unit_vectors

from pictoglyphml.analysis.umap_policy import legacy_umap

import argparse
import hashlib
import inspect
import io
import json
import re
import tarfile
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from pictoglyphml.configuration import ingestion as IC

PROFILE_FIELDS = ('model', 'revision', 'device', 'hardware', 'dtype', 'torch', 'transformers', 'numpy', 'pillow', 'encoder_sha256')
MODEL = 'google/siglip2-base-patch16-naflex'
REVISION = 'b53b807d3a2d5e2b3911292f2d69e5341cdc064c'
MAX_BYTES = 32 * 1024 * 1024
MAX_NESTED = 256 * 1024 * 1024
STATUSES = {'EXPLORATORY_MULTISCRIPT_IMAGE_EMBEDDINGS', 'EXPLORATORY_ARCHIVE_IMAGE_EMBEDDINGS'}


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def is_sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def load_runs(runs):
    profile = None
    items, vectors, sources = [], [], []
    seen = {}
    duplicates = []
    for run in sorted({Path(p).resolve(strict=True) for p in runs}):
        summary = json.loads((run / 'summary.json').read_text())
        if summary.get('status') not in STATUSES or summary.get('training_approved') is not False:
            raise ValueError(f'Unsupported or non-exploratory run: {run}')
        configuration = summary['protocol']['profile']
        if any(not configuration.get(k) for k in PROFILE_FIELDS) or configuration['model'] != MODEL or configuration['revision'] != REVISION or not is_sha(configuration['encoder_sha256']):
            raise ValueError(f'Unverified encoder profile: {run}')
        key = {k: configuration[k] for k in PROFILE_FIELDS}
        if profile is not None and key != profile:
            raise ValueError(f'Incompatible model/runtime profile: {run}')
        profile = key
        if summary['records'] == 0:
            sources.append({'run': str(run), 'records': 0, 'summary_sha256': digest(run / 'summary.json')})
            continue
        with (run / 'observations.jsonl').open(encoding='utf-8') as f:
            rows = [json.loads(line) for line in f if line.strip()]
        with np.load(run / 'embeddings.npz', allow_pickle=False) as data:
            ids, x = data['record_ids'], data['vectors'].astype(np.float32)
        if ids.ndim != 1 or x.shape != (len(ids), IC.SIGLIP_EMBEDDING_DIMENSION) or len(rows) != len(ids) or len(rows) != summary['records'] or len(set(ids.tolist())) != len(ids):
            raise ValueError(f'Invalid dimensions, record count or repeated ID: {run}')
        if not valid_unit_vectors(x, len(ids), IC.SIGLIP_EMBEDDING_DIMENSION):
            raise ValueError(f'Invalid unit vectors: {run}')
        lookup = {row['record_id']: row for row in rows}
        if len(lookup) != len(rows) or set(lookup) != set(ids.tolist()):
            raise ValueError(f'Record ID mismatch: {run}')
        for i, record_id in enumerate(ids.tolist()):
            row = lookup[record_id]
            checksum = row.get('image_sha256')
            if not is_sha(checksum) or row.get('training_approved', False) is not False or row.get('canonical_observation', False) is not False:
                raise ValueError(f'Invalid exploratory record: {record_id}')
            if row.get('partition', 'unassigned') != 'unassigned' or row.get('source_partition') == 'reserved':
                raise ValueError(f'Unexpected partition: {record_id}')
            row = {**row, 'run': str(run), 'source_root': summary['protocol']['root']}
            row.pop('thumbnail', None)
            if checksum in seen:
                first = seen[checksum]
                if float(vectors[first] @ x[i]) < .999:
                    raise ValueError(f'Same image has materially different embeddings: {checksum}')
                duplicates.append({'retained': items[first]['record_id'], 'duplicate': row})
                continue
            seen[checksum] = len(items)
            items.append(row)
            vectors.append(x[i])
        sources.append({'run': str(run), 'records': len(rows), **{f'{name}_sha256': digest(run / name) for name in ('summary.json', 'observations.jsonl', 'embeddings.npz')}})
    if len(items) < 4:
        raise ValueError('At least four distinct images required')
    return items, np.stack(vectors), profile, sources, duplicates


def neighbour_lists(x, rows, k=10):
    groups = np.asarray([r['collection'] for r in rows])
    output = []
    for start in range(0, len(x), 128):
        scores = x[start:start+128] @ x.T
        for j, score in enumerate(scores):
            i = start + j
            score[i] = -np.inf
            order = np.argsort(-score, kind='stable')
            def entries(indices):
                return [[int(p), float(np.clip(score[p], -1, 1))] for p in indices[:k] if np.isfinite(score[p])]
            output.append({'all': entries(order), 'other_collection': entries(order[groups[order] != groups[i]])})
    return output


def projections(x, seed, skip_umap=False):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    n = len(x)
    reduced = PCA(n_components=min(50, n-1, x.shape[1]), random_state=seed).fit_transform(x)
    coords = {}
    for d in (2, 3):
        print(f'PCA {d}D', flush=True)
        coords[f'PCA {d}D'] = reduced[:, :d]
        if not skip_umap:
            import umap
            print(f'UMAP {d}D', flush=True)
            coords[f'UMAP {d}D'] = legacy_umap(umap.UMAP, n_components=d, n_neighbors=min(15,n-1), min_dist=.1, metric='cosine', random_state=seed, n_jobs=1, init='random').fit_transform(x)
        print(f't-SNE {d}D', flush=True)
        options = {'max_iter' if 'max_iter' in inspect.signature(TSNE).parameters else 'n_iter': 1000}
        coords[f't-SNE {d}D'] = TSNE(n_components=d, perplexity=min(30., (n-1)/3), init='pca', learning_rate='auto', random_state=seed, **options).fit_transform(reduced)
    if any(not np.isfinite(y).all() for y in coords.values()):
        raise ValueError('Invalid projection coordinates')
    return coords


def checked_path(root, value):
    root = Path(root).resolve(strict=True)
    rel = PurePosixPath(value)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError('Unsafe source path')
    path = (root / value).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Source outside root or not a file')
    return path


def limited(stream, limit=MAX_BYTES):
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('Image byte limit')
    return data


def zip_member(z, name, offset, limit=MAX_BYTES):
    matches = [i for i in z.infolist() if i.filename == name and (offset is None or i.header_offset == offset)]
    if len(matches) != 1 or matches[0].is_dir() or matches[0].file_size > limit:
        raise ValueError('Missing, ambiguous or oversized ZIP member')
    with z.open(matches[0]) as f:
        return limited(f, limit)


def source_images(path, rows):
    kind = rows[0]['kind']
    if kind == 'image':
        with path.open('rb') as f:
            data = limited(f)
        for row in rows:
            yield row, data
    elif kind == 'zip':
        with zipfile.ZipFile(path) as z:
            nested = defaultdict(list)
            for row in rows:
                meta = row.get('source_row_metadata', {})
                if meta.get('nested_archive_member'):
                    nested[(meta['nested_archive_member'], meta['nested_archive_offset'])].append(row)
                else:
                    yield row, zip_member(z, row['archive_member_or_row'], meta.get('archive_member_offset'))
            for (name, offset), members in nested.items():
                with tempfile.SpooledTemporaryFile(max_size=8*1024*1024) as spool:
                    matches = [i for i in z.infolist() if i.filename == name and i.header_offset == offset and i.file_size <= MAX_NESTED]
                    if len(matches) != 1:
                        raise ValueError('Missing nested archive')
                    with z.open(matches[0]) as f:
                        remaining = MAX_NESTED + 1
                        while remaining:
                            chunk = f.read(min(remaining, 1024*1024))
                            if not chunk:
                                break
                            spool.write(chunk)
                            remaining -= len(chunk)
                        if not remaining or spool.tell() != matches[0].file_size:
                            raise ValueError('Nested size mismatch')
                    spool.seek(0)
                    with zipfile.ZipFile(spool) as inner:
                        for row in members:
                            meta = row['source_row_metadata']
                            yield row, zip_member(inner, meta['nested_image_member'], meta['archive_member_offset'])
    elif kind == 'tar':
        wanted = {(r['archive_member_or_row'], r['source_row_metadata']['archive_member_offset']): r for r in rows}
        with tarfile.open(path, 'r|*') as archive:
            for member in archive:
                row = wanted.pop((member.name, member.offset), None)
                if row is not None:
                    if not member.isfile() or member.size > MAX_BYTES:
                        raise ValueError('Invalid TAR image')
                    with archive.extractfile(member) as f:
                        yield row, limited(f)
                if not wanted:
                    break
    elif kind == 'parquet':
        from pictoglyphml.embeddings.multiscript_embeddings import parquet_rows
        wanted = {int(r['row_index'] if 'row_index' in r else r['archive_member_or_row']): r for r in rows}
        for i, data in parquet_rows(path, max(wanted)+1):
            if i in wanted:
                yield wanted.pop(i), data
            if not wanted:
                break
    else:
        raise ValueError('Unsupported image source')


def thumbnails(rows, output):
    folder = output / 'thumbnails'
    folder.mkdir()
    groups = defaultdict(list)
    issues = []
    for row in rows:
        groups[(row['source_root'], row['path'])].append(row)
    for (root, path), members in groups.items():
        try:
            for row, data in source_images(checked_path(root, path), members):
                try:
                    if data is None or len(data) > MAX_BYTES or hashlib.sha256(data).hexdigest() != row['image_sha256']:
                        raise ValueError('Image bytes differ from embedding evidence')
                    with Image.open(io.BytesIO(data)) as image:
                        if image.width * image.height > 25_000_000:
                            raise ValueError('Pixel limit')
                        image = image.convert('RGB')
                        image.thumbnail((220, 220))
                        image.save(folder / (row['image_sha256']+'.png'))
                    row['thumbnail'] = 'thumbnails/' + row['image_sha256'] + '.png'
                except (ValueError, OSError, Image.DecompressionBombError) as exc:
                    issues.append({'record_id': row['record_id'], 'reason': str(exc)})
        except (ValueError, OSError, KeyError, ImportError, RuntimeError, zipfile.BadZipFile, tarfile.TarError) as exc:
            issues.append({'path': path, 'reason': str(exc)})
    return issues


def safe_json(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')


def render(output, rows, coords, neighbours):
    from plotly.offline import get_plotlyjs
    data = {'rows': rows, 'coords': {k: v.tolist() for k,v in coords.items()}, 'neighbours': neighbours}
    (output / 'plotly.min.js').write_text(get_plotlyjs(), encoding='utf-8')
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><title>PictoGlyph | Multiscript explorer</title><script src="plotly.min.js"></script><style>
body{font:15px system-ui;margin:24px;color:#263b40;background:#f7f8f7}h1{margin-bottom:5px}label{display:inline-block;margin:8px 15px 8px 0}select,button{font:inherit;padding:6px}main{display:grid;grid-template-columns:minmax(0,2fr) minmax(280px,1fr);gap:16px}#plot,#details{background:white;border:1px solid #d3dedc;border-radius:8px;padding:10px;min-width:0}#plot{height:70vh}#details{overflow:auto;max-height:70vh}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}img{max-width:100%;max-height:220px;object-fit:contain}button{display:block;text-align:left;margin:5px 0;max-width:100%;overflow-wrap:anywhere}small{color:#52656a}@media(max-width:900px){main{grid-template-columns:1fr}}
</style><h1>Multiscript visual evidence</h1><p>Exploratory raw 768-dimensional image embeddings. Collection labels are source hints, not verified script identities. Projections do not establish historical relationships.</p><label>Projection <select id="projection"></select></label><label>Colour by <select id="colour"><option value="collection">Collection</option><option value="source_script_hint">Recorded script hint</option><option value="source_language_code">Language code</option><option value="content_granularity">Image granularity</option><option value="source_partition">Source partition</option></select></label><label>Collection <select id="collection"><option value="">All</option></select></label><main><div id="plot"></div><div id="details"><h2>Inspect evidence</h2><p>Click a point. Neighbours are computed in the original 768-dimensional space, not in the projection.</p></div></main><script id="payload" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('payload').textContent), rows=data.rows;
const el=id=>document.getElementById(id), option=(select,value)=>{const o=document.createElement('option');o.value=o.textContent=value;select.append(o)};
Object.keys(data.coords).forEach(x=>option(el('projection'),x)); [...new Set(rows.map(r=>r.collection))].sort().forEach(x=>option(el('collection'),x));
const value=(r,k)=>r[k]||'Unknown';
function show(){const name=el('projection').value, coords=data.coords[name], field=el('colour').value, selected=el('collection').value, is3=name.endsWith('3D'), groups=new Map(); rows.forEach((r,i)=>{if(selected&&selected!==r.collection)return;const key=value(r,field);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(i)});const traces=[...groups].map(([name,ids])=>{const t={name,type:is3?'scatter3d':'scattergl',mode:'markers',x:ids.map(i=>coords[i][0]),y:ids.map(i=>coords[i][1]),customdata:ids,hovertext:ids.map(i=>rows[i].collection),hovertemplate:'%{hovertext}<extra></extra>',marker:{size:is3?3:6,opacity:.75}};if(is3)t.z=ids.map(i=>coords[i][2]);return t});Plotly.react('plot',traces,{margin:{l:40,r:20,t:20,b:35},legend:{orientation:'h'},paper_bgcolor:'#fff',plot_bgcolor:'#fff',scene:{xaxis:{title:'1'},yaxis:{title:'2'},zaxis:{title:'3'}}},{responsive:true,displaylogo:false}).then(()=>{const p=el('plot');if(p.removeAllListeners)p.removeAllListeners('plotly_click');p.on('plotly_click',e=>inspect(e.points[0].customdata))})}
function node(tag,text,parent){const n=document.createElement(tag);n.textContent=text;parent.append(n);return n}
function inspect(i){const r=rows[i], d=el('details');d.replaceChildren();node('h2',r.collection,d);if(r.thumbnail){const im=document.createElement('img');im.src=r.thumbnail;im.alt='Checksum-verified source thumbnail';d.append(im)}else node('p','Thumbnail not generated or source unavailable.',d);node('h3','Evidence',d);node('pre',JSON.stringify(r,null,2),d);for(const [key,title] of [['all','Nearest visual matches'],['other_collection','Matches outside this collection']]){node('h3',title,d);for(const [j,score] of data.neighbours[i][key]){const b=node('button',rows[j].collection+' — cosine '+score.toFixed(4),d);b.onclick=()=>inspect(j)}}}['projection','colour','collection'].forEach(k=>el(k).onchange=show);show();
</script></html>'''
    (output / 'index.html').write_text(page.replace('__DATA__', safe_json(data)), encoding='utf-8')


def run(runs, output, seed=IC.EXPLORATORY_SEED, skip_umap=False, include_thumbnails=False):
    output = Path(output).resolve()
    rows, x, profile, sources, duplicates = load_runs(runs)
    if any(output.is_relative_to(Path(s['run'])) for s in sources) or any(output.is_relative_to(root) for root in {Path(r['source_root']).resolve() for r in rows}):
        raise ValueError('Choose output outside input run and source data')
    if output.exists():
        raise ValueError('Choose fresh explorer output')
    if len(rows) > 15000:
        raise ValueError('Explorer limited to 15,000 unique images; use fewer runs')
    output.mkdir(parents=True)
    coords = projections(x, seed, skip_umap)
    nearest = neighbour_lists(x, rows)
    issues = thumbnails(rows, output) if include_thumbnails else []
    render(output, rows, coords, nearest)
    (output/'duplicates.json').write_text(json.dumps(duplicates, indent=2), encoding='utf-8')
    (output/'thumbnail_issues.json').write_text(json.dumps(issues, indent=2), encoding='utf-8')
    summary = {'status':'EXPLORATORY_VISUALISATION_ONLY','records':len(rows),'exact_duplicate_images_removed':len(duplicates),'collections':dict(Counter(r['collection'] for r in rows)), 'granularity':dict(Counter(r.get('content_granularity','UNKNOWN') for r in rows)), 'profile':profile,'inputs':sources,'projections':list(coords),'seed':seed,'thumbnails':sum('thumbnail' in r for r in rows),'thumbnail_issue_count':len(issues),'implementation_sha256':digest(__file__),'notes':['Only compatible archive and multiscript run exports. No reserved MMM data loaded.','No inference, training, canonical observations or historical relationship claims. Exact-byte deduplication does not remove near duplicates.','All neighbours use original unit vectors; projection coordinates are descriptive only.','Thumbnails are optional for authorised local research only; source rights remain unverified.']}
    (output/'summary.json').write_text(json.dumps(summary,indent=2), encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=IC.EXPLORATORY_SEED)
    p.add_argument('--skip-umap',action='store_true')
    p.add_argument('--include-thumbnails',action='store_true',help='Only if permitted for local research; never publish unverified images')
    a = p.parse_args()
    run(a.run,a.output,a.seed,a.skip_umap,a.include_thumbnails)


if __name__ == '__main__':
    main()
