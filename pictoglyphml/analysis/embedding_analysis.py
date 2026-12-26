"""Offline, provenance-linked inspection of frozen PictoGlyph development embeddings."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pictoglyphml.experiments import research_common as c
from pictoglyphml.experiments import symbol_sets as h
from pictoglyphml.experiments import multiple_prototypes as p
from pictoglyphml.experiments import image_augmentation as a
from pictoglyphml.experiments import observation_views as v


SPACE_NAMES = {'raw': 'Raw SigLIP2 (original)', 'visual': 'Learned visual-only', 'fused_visual': 'Visual branch of fused encoder', 'metadata': 'Learned metadata (style)', 'fused': 'Fused occurrence', 'collective': 'Collective fused symbol'}


def choose_sample(data, limit, seed):
    rng = np.random.default_rng(seed)
    chosen = set(range(data.n, len(data.rows)))
    for label in range(len(data.classes)):
        candidates = np.flatnonzero(data.y[:data.n].cpu().numpy() == label)
        chosen.add(int(rng.choice(candidates)))
    if limit < len(chosen):
        raise ValueError(f'--limit must be at least {len(chosen)} to retain all validation queries and one reference per class')
    rest = sorted(set(range(data.n)) - chosen)
    chosen.update(rng.choice(rest, min(len(rest), limit-len(chosen)), replace=False).tolist())
    return sorted(chosen)


def load_branch(data, path, key):
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z['rows'], np.arange(len(data.rows))):
            raise ValueError('Branch row index mismatch')
        x = np.asarray(z[key], dtype=np.float32)
    if x.ndim != 2 or len(x) != len(data.rows) or not np.isfinite(x).all():
        raise ValueError(f'Invalid {key} branch')
    norms = np.linalg.norm(x, axis=1)
    expected = data.m.ne(0).any(1).cpu().numpy() if key == 'metadata' else np.ones(len(x), dtype=bool)
    if not np.allclose(norms[expected], 1, atol=2e-5) or np.any(norms[~expected] > 1e-8):
        raise ValueError(f'Invalid {key} branch norms or missingness')
    if key == 'metadata':
        _, inverse = np.unique(data.m.cpu().numpy(), axis=0, return_inverse=True)
        for group in np.unique(inverse):
            ids = np.flatnonzero(inverse == group)
            if not np.allclose(x[ids], x[ids[0]], atol=2e-5, rtol=2e-5):
                raise ValueError('Identical encoded metadata produced inconsistent embeddings')
            x[ids] = x[ids[0]]
    return x


def neighbours(matrix, query_ids, reference_count, k=5, device='cpu'):
    x = torch.as_tensor(matrix, device=device, dtype=torch.float32)
    norms = x.norm(dim=1).cpu().numpy()
    missing_reference = norms[:reference_count] <= 1e-8
    x = torch.nn.functional.normalize(x, dim=1)
    result = {}
    for start in range(0, len(query_ids), 64):
        ids = query_ids[start:start+64]
        scores = (x[ids] @ x[:reference_count].T).cpu().numpy()
        for i, s in zip(ids, scores):
            if norms[i] <= 1e-8:
                result[str(i)] = {'items': [], 'best_ties': 0, 'reason': 'No recorded encoded metadata'}
                continue
            s[missing_reference] = -np.inf
            if i < reference_count:
                s[i] = -np.inf
            valid = np.flatnonzero(np.isfinite(s))
            order = valid[np.argsort(-s[valid], kind='stable')[:k]]
            result[str(i)] = {'items': [[int(j), float(s[j])] for j in order], 'best_ties': int(np.sum(s >= s[order[0]]-1e-7)) if len(order) else 0}
    return result


def retrieval_rows(data, scores, k=10):
    scores = scores.cpu().numpy()
    labels = data.y[data.n:].cpu().numpy()
    output = []
    for i, (s, target) in enumerate(zip(scores, labels), data.n):
        order = np.argsort(-s, kind='stable')[:k]
        rank = int(np.sum(s >= s[target]-1e-7)) if target >= 0 else 0
        output.append({'row': i, 'rank': rank, 'best_ties': int(np.sum(s >= s[order[0]]-1e-7)), 'predictions': [[int(j), float(s[j])] for j in order], 'true_score': float(s[target]) if target >= 0 else None})
    return output


def frequency_reports(data, results, output):
    counts = Counter(data.labels[:data.n])
    documents = defaultdict(set)
    for label, row in zip(data.labels[:data.n], data.rows[:data.n]):
        documents[label].add(row['document_component'])
    groups = defaultdict(list); confusion = Counter(); detail = []
    for arm, rows in results.items():
        for r in rows:
            label = data.labels[r['row']]; rank = r['rank']; n = counts[label]
            bucket = '0 (unsupported)' if n == 0 else '1–4' if n < 5 else '5–19' if n < 20 else '20–99' if n < 100 else '100+'
            predicted = data.classes[r['predictions'][0][0]] if r['best_ties'] == 1 else '(tied best)'
            groups[arm, bucket].append((label, rank)); groups[arm, 'all'].append((label, rank))
            if rank != 1:
                confusion[arm, label, predicted] += 1
            detail.append([arm, r['row'], label, predicted, n, len(documents[label]), rank, r['best_ties'], r['true_score'], r['predictions'][0][1], data.rows[r['row']]['sha256']])
    def write(name, header, rows):
        with (output/name).open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f); w.writerow(header); w.writerows(rows)
    summary = []
    for (arm,bucket), items in sorted(groups.items()):
        ranks = np.array([r for _,r in items]); by_class = defaultdict(list)
        for label,r in items: by_class[label].append(r == 1)
        summary.append(dict(arm=arm, bucket=bucket, queries=len(items), classes=len(by_class), unsupported=int((ranks==0).sum()), top_1=float((ranks==1).mean()), top_5=float(((ranks>0)&(ranks<=5)).mean()), top_10=float(((ranks>0)&(ranks<=10)).mean()), mrr=float((1/np.where(ranks>0,ranks,np.inf)).mean()), macro_top_1=float(np.mean([np.mean(x) for x in by_class.values()]))))
    write('frequency.csv', list(summary[0]), [r.values() for r in summary])
    write('query_errors.csv', ['arm','row','true_symbol','predicted_symbol','reference_occurrences','reference_document_components','conservative_rank','best_ties','true_score','best_score','sha256'], detail)
    write('confusions.csv', ['arm','true_symbol','predicted_symbol','queries'], [(*key,n) for key,n in confusion.most_common()])
    return summary, counts, documents


def make_projections(spaces, sample, methods, seed):
    maps = {}; skipped = {}
    for name, matrix in spaces.items():
        ids = list(range(len(matrix))) if name == 'collective' else sample
        if name == 'metadata':
            ids = [i for i in ids if np.linalg.norm(matrix[i]) > 1e-8]
        x = matrix[ids]
        distinct = len(np.unique(x, axis=0)) if len(x) else 0
        for method in methods:
            for dim in (2,3):
                key = f'{name}/{method}/{dim}D'
                if name == 'metadata' and method != 'pca':
                    skipped[key] = 'Discrete metadata signatures: nonlinear maps would imply misleading continuous structure'; continue
                if distinct <= dim or min(x.shape) < dim:
                    skipped[key] = 'Insufficient distinct vectors or dimensions'; continue
                try:
                    points, settings = v.project_points(x, method, dim, seed)
                except (ImportError, ValueError) as exc:
                    skipped[key] = str(exc); continue
                maps[key] = {'space': name, 'method': method, 'dim': dim, 'ids': ids, 'points': points.tolist(), 'settings': settings, 'distinct': distinct}
                print(f'{key}: {len(ids)} points', flush=True)
    return maps, skipped


class PreviewLocator(a.SourceLocator):
    def locate_preview(self, row):
        if row['partition'] not in ('reference','validation'):
            raise ValueError('Reserved test previews are forbidden')
        value = row.get('relative_path') or row.get('image_path') or row.get('path')
        if not value: raise ValueError('No source image path')
        rel = Path(value.replace('\\','/'))
        if '..' in rel.parts: raise ValueError('Unsafe source path')
        direct = [rel] if rel.is_absolute() else [root/rel for root in self.roots]
        found = self.verified(direct, row['sha256'])
        if found is not None: return found
        if self.index is None:
            self.index = defaultdict(list)
            for root in self.roots[1:] or self.roots:
                for path in root.rglob('*'):
                    if path.is_file(): self.index[path.name].append(path)
        found = self.verified(self.index.get(rel.name, []), row['sha256'])
        if found is None: raise ValueError('No checksum-matched source image')
        return found


def previews(data, ids, root, output):
    if root is None: return {}, {'requested': 0, 'available': 0, 'note': 'No --image-root supplied'}
    locator = PreviewLocator(root); folder = output/'previews'; folder.mkdir()
    available = {}; failures = {}
    for i in sorted(ids):
        try:
            path = locator.locate_preview(data.rows[i])
            with Image.open(path) as im:
                im = im.convert('RGB'); im.thumbnail((160,160)); im.save(folder/f'{i}.png')
            available[str(i)] = f'previews/{i}.png'
        except (ValueError, OSError) as exc:
            failures[str(i)] = str(exc)
    return available, {'requested': len(ids), 'available': len(available), 'failures': failures}


def write_dashboard(output, payload):
    from plotly.offline import get_plotlyjs
    (output/'plotly.min.js').write_text(get_plotlyjs(), encoding='utf-8')
    safe = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    (output/'index.html').write_text(HTML.replace('__PAYLOAD__', safe), encoding='utf-8')


def run(data, args):
    supports, matrices, previous, hashes = p.verify_inputs(data, args.training, [args.seed], [args.support])
    support = supports[args.seed]; groups = [(label, None, support[label][:args.support]) for label in range(len(data.classes))]
    sample = choose_sample(data, args.limit, args.seed)
    config = json.loads((args.training/'configuration.json').read_text())
    common = [i for i,name in enumerate(data.classes) if name in config['common_cohort_classes']]
    results = {}; proto = None
    for modality in p.MODALITIES:
        vectors = torch.as_tensor(matrices[args.seed, modality, args.gallery], device=data.device)
        scores, symbols = p.score_groups(data, vectors, groups)
        p.verify_baseline(p.evaluate(data,scores,common), previous,args.seed,modality,args.gallery,args.support)
        results[modality] = retrieval_rows(data,scores)
        if modality == 'fused': proto = symbols.cpu().numpy()
    branch = args.training/f'seed-{args.seed}'/'fused_consistency'/args.gallery/'occurrence_embeddings.npz'
    spaces = {'raw': data.x.cpu().numpy(), 'visual': matrices[args.seed,'visual',args.gallery], 'fused_visual': load_branch(data,branch,'visual'), 'metadata': load_branch(data,branch,'metadata'), 'fused': matrices[args.seed,'fused',args.gallery], 'collective': proto}
    args.output.mkdir(parents=True, exist_ok=False)
    frequency, counts, docs = frequency_reports(data, results, args.output)
    maps, skipped = make_projections(spaces,sample,args.methods,args.seed)
    if not maps: raise ValueError('No valid projections')
    near = {name: neighbours(matrix,sample,data.n,device=data.device) for name,matrix in spaces.items() if name != 'collective'}
    near['collective'] = neighbours(proto,list(range(len(proto))),len(proto),device=data.device)
    preview_ids = set(sample) | {i for _,_,members in groups for i in members}
    for name, records in near.items():
        if name != 'collective': preview_ids.update(j for r in records.values() for j,_ in r['items'])
    images, image_audit = previews(data,preview_ids,args.image_root,args.output)
    rows = [{'row': i, 'symbol': label, 'source': r['source_document'], 'component': r['document_component'], 'partition': r['partition'], 'sha256': r['sha256'], 'style': r.get('style') or 'Not recorded', 'path': r.get('relative_path',''), 'metadata': {k:r.get(k) for k in c.METADATA_FIELDS}, 'reference_count': counts[label], 'document_count': len(docs[label])} for i,(label,r) in enumerate(zip(data.labels,data.rows))]
    payload = {'seed': args.seed, 'support': args.support, 'gallery': args.gallery, 'reference':data.n, 'validation':len(data.rows)-data.n, 'classes':data.classes, 'rows':rows, 'sample':sample, 'maps':maps, 'skipped':skipped, 'neighbours':near, 'retrieval':{name:{str(r['row']):r for r in items} for name,items in results.items()}, 'members':{str(label):members for label,_,members in groups}, 'images':images, 'frequency':frequency, 'names':SPACE_NAMES}
    write_dashboard(args.output,payload)
    c.write_json(args.output/'projection_data.json',payload)
    c.write_json(args.output/'configuration.json',{'status':'DEVELOPMENT_VALIDATION_ONLY','baseline_reproduced':True,'training':str(args.training),'input_sha256':hashes,'implementation_sha256':c.sha(__file__),'seed':args.seed,'support':args.support,'gallery':args.gallery,'sample_rows':sample,'metadata_vocabulary':data.info['metadata_vocabulary'],'metadata_distinct_observed_signatures':int(len(np.unique(data.m[data.m.ne(0).any(1)].cpu().numpy(),axis=0))),'preview_audit':image_audit,'skipped':skipped,'note':'Single prespecified seed; descriptive maps fit jointly on reference and validation; no test vectors. Reference neighbours use full reference gallery and exclude self. Metadata ties are not identity evidence. Raw map uses original images even if pooled gallery selected.'})
    print(f'Open {args.output/"index.html"}',flush=True)
    return payload


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','training','output'): parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--image-root',type=Path)
    parser.add_argument('--device',default='auto'); parser.add_argument('--seed',type=int,default=17); parser.add_argument('--support',type=int,default=10)
    parser.add_argument('--limit',type=int,default=2500); parser.add_argument('--gallery',choices=p.GALLERIES,default='original_gallery')
    parser.add_argument('--methods',nargs='+',choices=('pca','umap','tsne'),default=['pca','umap','tsne'])
    args=parser.parse_args(); args.dataset=None; args.methods=list(dict.fromkeys(args.methods))
    if args.seed<0 or args.support<1 or args.limit<4: parser.error('Invalid seed, support or limit')
    run(c.load(args),args)


HTML = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PictoGlyph | Embedding inspection</title><script src="plotly.min.js"></script><style>
:root{font-family:system-ui,sans-serif;color:#29383b;background:#f2f1ed}*{box-sizing:border-box}body{margin:0}header{padding:22px 28px;background:#263d43;color:#fff}h1{font-size:24px;margin:0}h2{font-size:17px;margin:0 0 10px}p{line-height:1.5}header p{margin:7px 0 0;color:#d4dedf}.wrap{max-width:1600px;margin:auto;padding:20px;display:grid;gap:16px}.panel{background:white;border:1px solid #d9dcd7;border-radius:10px;padding:15px}.controls{display:flex;flex-wrap:wrap;gap:12px}label{display:grid;gap:5px;font-size:13px;color:#465a5d}select{padding:8px;border:1px solid #b9c5c4;border-radius:5px;max-width:350px;background:white;font:inherit}.layout{display:grid;grid-template-columns:minmax(0,2fr) minmax(290px,1fr);gap:16px}.muted{font-size:13px;color:#59686b}.scroll{max-height:650px;overflow:auto}#plot{height:580px}.evidence{display:flex;align-items:center;gap:10px;border-top:1px solid #e1e4e0;padding:8px 0;font-size:13px}.evidence img{width:64px;height:64px;object-fit:contain;background:#eee}.evidence div{min-width:0;overflow-wrap:anywhere}button{cursor:pointer;padding:5px 9px;border:1px solid #acbaba;border-radius:5px;background:#f6f8f6;color:#29383b}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:7px;border-bottom:1px solid #e3e6e1}td.num{text-align:right}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}a{color:#326d77}details{margin-top:12px}summary{cursor:pointer;font-weight:600} @media(max-width:900px){.layout{grid-template-columns:1fr}#plot{height:450px}}
</style></head><body><header><h1>PictoGlyph · Embedding inspection</h1><p id="subtitle"></p></header><main class="wrap"><section class="panel"><div class="controls"><label>Embedding / projection<select id="map"></select></label><label>Colour by<select id="colour"><option value="partition">Partition</option><option value="style">Writing style</option><option value="symbol">Selected symbol</option></select></label><label>Symbol<select id="symbol"></select></label><label>Occurrence<select id="occ"></select></label></div><p class="muted">Select a symbol or click a point. All maps use the same occurrence sample where possible; missing metadata is excluded. Axes across independently fitted maps are not directly comparable. These are descriptive maps, not evidence of historical equivalence.</p></section><div class="layout"><section class="panel"><div id="plot"></div><p id="mapnote" class="muted"></p></section><section class="panel scroll"><h2>Evidence inspector</h2><div id="details"></div></section></div><section class="panel"><h2>Validation performance by reference frequency</h2><p class="muted">Single seed, original validation images, full symbol gallery. Rank 0 denotes unsupported; ties are conservative. Counts are genuine reference parents, not augmented views.</p><div id="frequency"></div><p><a href="frequency.csv">Frequency CSV</a> · <a href="query_errors.csv">Query errors CSV</a> · <a href="confusions.csv">Confusions CSV</a> · <a href="configuration.json">Configuration and audit</a></p><details><summary>Skipped projections</summary><pre id="skipped"></pre></details></section></main><script id="payload" type="application/json">__PAYLOAD__</script><script>
'use strict';const D=JSON.parse(document.getElementById('payload').textContent), $=id=>document.getElementById(id), make=(tag,text)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e}, esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const labels=[...new Set(D.sample.map(i=>D.rows[i].symbol))].sort(), pct=x=>(100*x).toFixed(2)+'%', num=x=>Number(x).toFixed(4);let active=null;
function options(el,items){el.replaceChildren(...items.map(([v,t])=>{const e=make('option',t);e.value=v;return e}))}options($('map'),Object.keys(D.maps).map(k=>[k,D.names[D.maps[k].space]+' · '+D.maps[k].method.toUpperCase()+' '+D.maps[k].dim+'D']));options($('symbol'),labels.map(x=>[x,x]));$('subtitle').textContent=`Development only · seed ${D.seed} · ${D.gallery.replaceAll('_',' ')} · up to ${D.support} reference documents per symbol · ${D.reference} reference / ${D.validation} validation`;
function chooseSymbol(symbol,preferred){$('symbol').value=symbol;const ids=D.sample.filter(i=>D.rows[i].symbol===symbol);options($('occ'),ids.map(i=>[i,`${D.rows[i].partition} #${i} · ${D.rows[i].style}`]));active=ids.includes(preferred)?preferred:(ids.find(i=>D.rows[i].partition==='validation')??ids[0]);$('occ').value=active;}
function evidence(parent,i,score){const r=D.rows[i],row=make('div');row.className='evidence';if(D.images[i]){const img=make('img');img.src=D.images[i];img.alt=r.symbol;row.append(img)}const text=make('div');text.append(make('strong',r.symbol+' #'+i+(score===undefined?'':' · '+num(score))),make('div',r.partition+' · '+r.style),make('div',r.source));if(D.sample.includes(i)){const b=make('button','Inspect');b.onclick=()=>{chooseSymbol(r.symbol,i);render()};text.append(b)}row.append(text);parent.append(row)}
function heading(parent,s){parent.append(make('h3',s))}function inspect(){const el=$('details');el.replaceChildren();const r=D.rows[active];if(!r)return;evidence(el,active);el.append(make('p',`Reference images: ${r.reference_count} · document components: ${r.document_count}`),make('pre',JSON.stringify({sha256:r.sha256,path:r.path,component:r.component,metadata:r.metadata},null,2)));for(const arm of ['visual','fused']){const result=D.retrieval[arm][active];if(!result)continue;heading(el,arm+' retrieval · rank '+(result.rank||'unsupported'));if(result.best_ties>1)el.append(make('p',`${result.best_ties} tied best scores`));for(const [cls,score] of result.predictions.slice(0,5)){const b=make('button',D.classes[cls]+' '+num(score));b.onclick=()=>{chooseSymbol(D.classes[cls]);render()};el.append(b,document.createTextNode(' '))}}
for(const name of ['raw','visual','fused_visual','metadata','fused']){const near=D.neighbours[name][active];if(!near)continue;const d=make('details'),s=make('summary',D.names[name]+' · reference neighbours');d.append(s);if(near.reason)d.append(make('p',near.reason));if(near.best_ties>1)d.append(make('p',`${near.best_ties} tied best scores; displayed examples are arbitrary within ties.`));for(const [i,score] of near.items)evidence(d,i,score);el.append(d)}const cls=D.classes.indexOf(r.symbol);if(cls>=0){const d=make('details');d.open=true;d.append(make('summary','Collective prototype evidence · '+D.members[cls].length+' members'));for(const i of D.members[cls])evidence(d,i);d.append(make('p','Nearest symbol prototypes (cosine in full dimension)'));for(const [j,s] of D.neighbours.collective[cls].items)d.append(make('div',D.classes[j]+' '+num(s)));el.append(d)}}
function render(){const m=D.maps[$('map').value],symbol=$('symbol').value,colour=$('colour').value,groups=new Map();m.ids.forEach((id,k)=>{const r=m.space==='collective'?{symbol:D.classes[id],partition:'reference prototype',style:'mixed'}:D.rows[id];const selected=r.symbol===symbol, key=colour==='symbol'?(selected?'Selected symbol':'Other symbols'):r[colour];if(!groups.has(key))groups.set(key,[]);groups.get(key).push({id,k,r,selected})});const traces=[];for(const [key,items] of groups){const trace={type:m.dim===3?'scatter3d':'scattergl',mode:'markers',name:key,x:items.map(t=>m.points[t.k][0]),y:items.map(t=>m.points[t.k][1]),customdata:items.map(t=>t.id),text:items.map(t=>esc(t.r.symbol)+' · '+esc(t.r.partition)+' · '+esc(t.r.style)),hovertemplate:'%{text}<extra></extra>',marker:{size:items.map(t=>t.selected?9:4),opacity:.72}};if(m.dim===3)trace.z=items.map(t=>m.points[t.k][2]);if(colour==='symbol')trace.marker.color=key==='Selected symbol'?'#b56b42':'#9badae';traces.push(trace)}const axis=i=>m.method==='pca'?`PC${i+1} (${pct(m.settings.explained_variance_ratio[i])})`:m.method.toUpperCase()+' '+(i+1);const layout={margin:{t:24,r:12,b:45,l:55},paper_bgcolor:'#fff',plot_bgcolor:'#fff',legend:{orientation:'h'},uirevision:$('map').value};if(m.dim===3)layout.scene={xaxis:{title:axis(0)},yaxis:{title:axis(1)},zaxis:{title:axis(2)}};else{layout.xaxis={title:axis(0)};layout.yaxis={title:axis(1)}}Plotly.react('plot',traces,layout,{responsive:true,displaylogo:false}).then(g=>{g.removeAllListeners('plotly_click');g.on('plotly_click',event=>{const id=event.points[0].customdata;if(m.space==='collective')chooseSymbol(D.classes[id]);else chooseSymbol(D.rows[id].symbol,id);render()})});$('mapnote').textContent=`${m.ids.length} plotted points · ${m.distinct} distinct vectors. ${m.space==='metadata'?'Identical metadata vectors overlap; no jitter or invented structure. ':''}${D.gallery==='pooled_gallery'?'Raw map uses originals; learned reference maps use pooled views.':''}`;inspect()}
$('symbol').onchange=()=>{chooseSymbol($('symbol').value);render()};$('occ').onchange=()=>{active=Number($('occ').value);inspect()};$('map').onchange=render;$('colour').onchange=render;const table=make('table'),tr=make('tr');for(const s of ['Model','Reference count','Queries','Top 1','Macro Top 1','MRR'])tr.append(make('th',s));table.append(tr);for(const r of D.frequency){const row=make('tr');for(const s of [r.arm,r.bucket,r.queries,pct(r.top_1),pct(r.macro_top_1),num(r.mrr)])row.append(make('td',s));table.append(row)}$('frequency').append(table);$('skipped').textContent=JSON.stringify(D.skipped,null,2);chooseSymbol(labels[0]);render();
</script></body></html>'''

if __name__=='__main__': main()
