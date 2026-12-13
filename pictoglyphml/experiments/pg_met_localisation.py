"""Bounded MET localisation pilot, threshold validation and provisional crop review."""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from . import pg_met_screening as s
from . import pg_research_common as c
from . import pg_release as release


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_batch(batch):
    batch = Path(batch).resolve(strict=True)
    summary = read_json(batch / 'summary.json')
    path = batch / 'queue.json'
    if c.sha(path) != summary['queue_sha256']:
        raise ValueError('Screening queue checksum mismatch')
    rows = read_json(path)
    if len(rows) != summary['sample_scored'] or len({r['candidate_id'] for r in rows}) != len(rows) or len({r['object_id'] for r in rows}) != len(rows):
        raise ValueError('Invalid screening queue count or repeated artefact')
    for r in rows:
        if not math.isfinite(r['screening_margin']):
            raise ValueError('Invalid margin')
    return summary, rows


def load_reviews(rows, review):
    lookup = {r['candidate_id']: r for r in rows}
    result = {}
    for r in c.read_csv(review):
        key = r['candidate_id']
        q = lookup.get(key)
        if q is None or key in result or any(r[k] != q[k] for k in ('object_id', 'image_sha256')) or r['decision'] not in s.DECISIONS or not r['reviewer'].strip():
            raise ValueError('Unknown, duplicate or incomplete screening review')
        result[key] = r
    if set(result) != set(lookup):
        raise ValueError('Complete the screening reviews before threshold analysis')
    return result


def binary_metrics(y, predicted):
    y, predicted = np.asarray(y, dtype=bool), np.asarray(predicted, dtype=bool)
    tp, fp, tn, fn = map(int, ((y & predicted).sum(), (~y & predicted).sum(), (~y & ~predicted).sum(), (y & ~predicted).sum()))
    def ratio(a, b):
        return a / b if b else None
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, recall=ratio(tp, tp+fn), specificity=ratio(tn, tn+fp), precision=ratio(tp, tp+fp), accuracy=ratio(tp+tn, len(y)))


def auc(y, scores):
    y, scores = np.asarray(y, dtype=bool), np.asarray(scores, dtype=float)
    pos, neg = scores[y], scores[~y]
    return float(((pos[:, None] > neg).sum() + .5*(pos[:, None] == neg).sum()) / (len(pos)*len(neg))) if len(pos) and len(neg) else None


def threshold_report(rows, reviews, minimum_recall=1., frozen=None):
    definite = [r for r in rows if reviews[r['candidate_id']]['decision'] in s.DECISIONS[:2]]
    y = np.array([reviews[r['candidate_id']]['decision'] == s.DECISIONS[0] for r in definite])
    scores = np.array([r['screening_margin'] for r in definite])
    if not 0 < minimum_recall <= 1 or not y.any() or y.all():
        raise ValueError('Require positive and negative definite reviews and valid recall target')
    thresholds = sorted(set(scores.tolist()), reverse=True)
    table = [{'threshold': v, **binary_metrics(y, scores >= v)} for v in thresholds]
    chosen = next(r['threshold'] for r in table if r['recall'] >= minimum_recall) if frozen is None else float(frozen)
    if not math.isfinite(chosen):
        raise ValueError('Invalid frozen threshold')
    return {'threshold': chosen, 'minimum_development_recall': minimum_recall, 'definite': len(y), 'excluded': len(rows)-len(y), 'auc': auc(y, scores), 'siglip': binary_metrics(y, scores >= chosen), 'catalogue_hint_auc': auc(y, [r['catalogue_hint'] for r in definite]), 'catalogue_hint': binary_metrics(y, [r['catalogue_hint'] for r in definite])}, table


def comparable_profile(old, new):
    # Viewer changes in V2 changed the module fingerprint, not the scoring method.
    keys = ('model', 'revision', 'device', 'hardware', 'dtype', 'torch', 'transformers', 'numpy', 'pillow', 'prompts', 'text_padding', 'text_max_length', 'image_encoder_sha256', 'batch_size')
    return all(k in old and k in new and old[k] == new[k] for k in keys)


def margins(scores, count):
    scores = np.asarray(scores, dtype=float)
    n = len(s.PROMPTS['writing'])
    if scores.shape != (count, n + len(s.PROMPTS['no_writing'])) or not np.isfinite(scores).all() or np.abs(scores).max() > 1.0001:
        raise ValueError('Invalid window cosine scores')
    return scores[:, :n].mean(1)-scores[:, n:].mean(1)


def select_pilot(rows, reviews, negatives, seed):
    positives = [r for r in rows if reviews[r['candidate_id']]['decision'] == s.DECISIONS[0]]
    negatives_all = sorted((r for r in rows if reviews[r['candidate_id']]['decision'] == s.DECISIONS[1]), key=lambda r: (-r['screening_margin'], r['candidate_id']))
    hard = negatives_all[:(negatives+1)//2]
    remaining = negatives_all[len(hard):]
    controls = hard + random.Random(seed).sample(remaining, min(negatives-len(hard), len(remaining)))
    selected = positives + controls + [r for r in rows if reviews[r['candidate_id']]['decision'] == 'UNCERTAIN']
    random.Random(seed).shuffle(selected)
    return selected


def starts(length, size):
    step = max(1, size//2)
    return sorted(set(range(0, length-size+1, step)) | {length-size})


def windows(box, scales, minimum=16):
    x0, y0, x1, y1 = box
    w, h = x1-x0, y1-y0
    result = set()
    for scale in scales:
        ww, hh = min(w, max(minimum, round(w*scale))), min(h, max(minimum, round(h*scale)))
        for x in starts(w, ww):
            for y in starts(h, hh):
                result.add((x0+x, y0+y, x0+x+ww, y0+y+hh))
    return sorted(result)


def iou(a, b):
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    total = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap
    return overlap/total if total else 0.


def propose(boxes, scores, limit, floor=0., overlap=.35):
    kept = []
    for i in sorted(range(len(boxes)), key=lambda i: (-float(scores[i]), boxes[i])):
        if scores[i] <= floor:
            break
        if all(iou(boxes[i], boxes[j]) <= overlap for j in kept):
            kept.append(i)
            if len(kept) >= limit:
                break
    return kept


def score_windows(image, boxes, encoder, batch_size):
    values = []
    for offset in range(0, len(boxes), batch_size):
        part = boxes[offset:offset+batch_size]
        values.extend(margins(encoder([image.crop(b) for b in part]), len(part)).tolist())
    return values


def preview(image, maxsize=1400):
    im = image.copy(); im.thumbnail((maxsize, maxsize), Image.Resampling.LANCZOS)
    buf = io.BytesIO(); im.save(buf, format='JPEG', quality=90)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')


def heatmap(image, boxes, scores, path):
    im = image.copy(); im.thumbnail((900, 900))
    w, h = im.size
    # Average over all overlapping windows rather than letting drawing order determine colour.
    sums = np.zeros((h,w), dtype=np.float32); counts = np.zeros((h,w), dtype=np.int32)
    for box, value in zip(boxes, scores):
        x0,y0,x1,y1 = box
        a,b = int(x0*w/image.width), int(y0*h/image.height)
        d,e = min(w, math.ceil(x1*w/image.width)), min(h, math.ceil(y1*h/image.height))
        sums[b:e,a:d] += value; counts[b:e,a:d] += 1
    mean = sums/np.maximum(counts,1)
    scale = max(float(np.max(np.abs(mean))), 1e-8)
    rgba = np.zeros((h,w,4), dtype=np.uint8)
    rgba[mean>0,:3] = (194,83,32); rgba[mean<0,:3] = (40,105,170)
    rgba[:,:,3] = np.asarray(np.abs(mean)/scale*165, dtype=np.uint8)
    Image.alpha_composite(im.convert('RGBA'), Image.fromarray(rgba)).convert('RGB').save(path)
    return scale


class FrozenEgyptianRetrieval:
    def __init__(self, cache, training, device, image_encoder, seed=17, support=10):
        import torch
        from . import pg_multiple_prototypes as p
        from .pg_observation_learning import ModalityFusionEncoder
        data = c.load(SimpleNamespace(cache=cache, dataset=None, device=device))
        if any(not name.startswith('Egyptian hieroglyphs::') for name in data.classes) or (data.info['model'], data.info['revision']) != (s.MODEL,s.REVISION):
            raise ValueError('Expected matching frozen Egyptian MMM encoder')
        supports, matrices, previous, hashes = p.verify_inputs(data, training, [seed], [support])
        gallery = 'pooled_gallery'
        path = training / f'seed-{seed}' / 'visual_consistency' / 'model.pt'
        checkpoint = torch.load(path, map_location=data.device, weights_only=True)
        expected = {'mode':'visual','classes':data.classes,'image_dim':data.x.shape[1],'metadata_dim':data.m.shape[1],'neighbour_dim':0}
        if any(checkpoint.get(k)!=v for k,v in expected.items()):
            raise ValueError('Visual checkpoint mismatch')
        self.model = ModalityFusionEncoder(checkpoint['image_dim'],checkpoint['metadata_dim'],0,len(data.classes),'visual',checkpoint['dimension']).to(data.device).eval().requires_grad_(False)
        self.model.load_state_dict(checkpoint["model"])
        groups = [(j,None,supports[seed][j][:support]) for j in range(len(data.classes))]
        z = torch.as_tensor(matrices[seed,'visual',gallery], device=data.device)
        scores, self.proto = p.score_groups(data,z,groups)
        common = [i for i,name in enumerate(data.classes) if name in read_json(training/'configuration.json')['common_cohort_classes']]
        p.verify_baseline(p.evaluate(data,scores,common),previous,seed,'visual',gallery,support)
        with torch.no_grad():
            reproduced = torch.nn.functional.normalize(self.model.visual(data.x[data.n:]),dim=1)
            if not torch.allclose(reproduced,z[data.n:],atol=2e-5,rtol=2e-5):
                raise ValueError('Visual checkpoint does not reproduce saved validation embeddings')
        self.device,self.classes,self.encoder = data.device,data.classes,image_encoder
        self.profile = {'arm':'visual_consistency_pooled_gallery','seed':seed,'support':support,'checkpoint_sha256':c.sha(path),'training_files':hashes,'cache':data.info,'note':'Closed-set Egyptian retrieval only, no open-set confidence or automatic label approval.'}

    def __call__(self, images):
        import torch
        with torch.no_grad():
            x = torch.as_tensor(self.encoder(images),device=self.device,dtype=torch.float32)
            z = torch.nn.functional.normalize(self.model.visual(x),dim=1)
            values, ids = (z @ self.proto.T).topk(min(5,len(self.classes)),dim=1)
        return [[{'symbol':self.classes[i],'cosine':v} for i,v in zip(row,score)] for row,score in zip(ids.cpu().tolist(),values.cpu().tolist())]


REGION_FIELDS = ['candidate_id','object_id','image_sha256','reviewer','decision','boxes_json','notes']
CROP_FIELDS = ['proposal_id','candidate_id','image_sha256','crop_sha256','reviewer','decision','script','label','notes']


def localise(batch, review, output, encoder, negatives=12, seed=2026, batch_size=8, retrieval=None, egyptian_objects=()):
    batch, review = Path(batch).resolve(strict=True), Path(review).resolve(strict=True)
    summary, rows = load_batch(batch); reviews = load_reviews(rows,review)
    root = Path(summary['dataset_root']).resolve(strict=True)
    if negatives < 0 or batch_size < 1:
        raise ValueError('Invalid controls or batch size')
    selected = select_pilot(rows,reviews,negatives,seed)
    if not set(egyptian_objects) <= {r['object_id'] for r in selected} or bool(egyptian_objects) != bool(retrieval):
        raise ValueError('Retrieval requires explicitly selected Egyptian object IDs in the pilot')
    profile = {**encoder.profile,'batch_size':batch_size}
    if not comparable_profile(summary['profile'],profile):
        raise ValueError('Use the same screening model, device, package versions and batch size')
    output = release.fresh(output,batch,root,review.parent)
    for folder in ('heatmaps','crops'):
        (output/folder).mkdir()
    report, table = threshold_report(rows,reviews)
    freeze = {'status':'FROZEN_DEVELOPMENT_THRESHOLD','training_approved':False,'development_queue_sha256':summary['queue_sha256'],'development_review_sha256':c.sha(review),'profile':summary['profile'],'development_objects':[r['object_id'] for r in rows],'development_image_hashes':[r['image_sha256'] for r in rows],**report,'rule':'Highest observed margin retaining all definite development positives; not a window threshold.'}
    c.write_json(output/'screening_threshold.json',freeze)
    s.write_csv(output/'threshold_sweep.csv',list(table[0]),table)
    region_queue, crop_queue, window_rows, region_rows, crop_rows, issues = [],[],[],[],[],[]
    started = time.perf_counter()
    for row in selected:
        cid = row['candidate_id']; begin = time.perf_counter()
        try:
            sha,image = s.verify_image(root,row)
            if sha != row['image_sha256']:
                raise ValueError('Source image checksum changed')
            original = np.asarray(encoder([image]),dtype=float)
            margins(original,1)
            if not np.allclose(original[0],row['prompt_scores'],atol=.005,rtol=0):
                raise ValueError('Full-image prompt score reproduction failed')
        except (OSError,ValueError,Image.DecompressionBombError) as exc:
            issues.append({'candidate_id':cid,'reason':str(exc)}); continue
        boxes = windows((0,0,image.width,image.height),(.75,.5,.33))
        values = score_windows(image,boxes,encoder,batch_size)
        regions = propose(boxes,values,4)
        for i,(b,v) in enumerate(zip(boxes,values)):
            window_rows.append({'candidate_id':cid,'stage':'region','bbox':json.dumps(b),'margin':v,'selected':i in regions})
        chosen = [{'bbox':list(boxes[i]),'margin':values[i]} for i in regions]
        for k,region in enumerate(chosen):
            region_rows.append({'candidate_id':cid,'region_index':k,'bbox':json.dumps(region['bbox']),'margin':region['margin']})
        heat_path = output/'heatmaps'/f'{cid}.jpg'
        scale = heatmap(image,boxes,values,heat_path)
        small = sorted({b for r in chosen for b in windows(r['bbox'],(.5,.25),minimum=12) if min(b[2]-b[0],b[3]-b[1])>=12 and b!=tuple(r['bbox'])})
        fine = score_windows(image,small,encoder,batch_size)
        selected_small = propose(small,fine,8)
        for i,(b,v) in enumerate(zip(small,fine)):
            window_rows.append({'candidate_id':cid,'stage':'crop','bbox':json.dumps(b),'margin':v,'selected':i in selected_small})
        images = [image.crop(small[i]) for i in selected_small]
        suggestions = retrieval(images) if images and row['object_id'] in egyptian_objects else [[] for _ in images]
        for i,crop,ranked in zip(selected_small,images,suggestions):
            box = list(small[i]); pid = s.digest([cid,box,'met-localisation-v1']); path = output/'crops'/f'{pid}.png'; crop.save(path)
            entry = {'proposal_id':pid,'candidate_id':cid,'object_id':row['object_id'],'image_sha256':sha,'bbox':box,'crop_sha256':c.sha(path),'crop_path':str(path.relative_to(output)),'margin':fine[i],'suggestions':ranked,'identity_status':'MODEL_SUGGESTED' if ranked else 'UNKNOWN','geometry_status':'PROPOSED_UNVERIFIED','partition':'unassigned','training_approved':False}
            crop_rows.append(entry);crop_queue.append({**entry,'preview':preview(crop,800),'width':image.width,'height':image.height})
        region_queue.append({'candidate_id':cid,'object_id':row['object_id'],'image_sha256':sha,'width':image.width,'height':image.height,'preview':preview(image),'heatmap':preview(Image.open(heat_path)),'regions':chosen,'heatmap_scale':scale,'screening_review':reviews[cid]['decision'],'seconds':time.perf_counter()-begin})
        print(f'{len(region_queue)}/{len(selected)}: {row["object_id"]}, {len(boxes)} coarse, {len(small)} fine windows, {len(images)} crop proposals',flush=True)
    s.write_csv(output/'windows.csv',['candidate_id','stage','bbox','margin','selected'],window_rows)
    s.write_csv(output/'regions.csv',['candidate_id','region_index','bbox','margin'],region_rows)
    s.write_csv(output/'symbol_candidates.csv',['proposal_id','candidate_id','object_id','image_sha256','bbox','crop_sha256','crop_path','margin','suggestions','identity_status','geometry_status','partition','training_approved'],[{**r,'bbox':json.dumps(r['bbox']),'suggestions':json.dumps(r['suggestions'])} for r in crop_rows])
    s.write_csv(output/'issues.csv',['candidate_id','reason'],issues)
    c.write_json(output/'region_queue.json',[{k:v for k,v in r.items() if k not in ('preview','heatmap')} for r in region_queue])
    c.write_json(output/'crop_queue.json',crop_rows)
    with (output/'observation_proposals.jsonl').open('w',encoding='utf-8') as f:
        for r in crop_rows:
            source = next(q for q in rows if q['candidate_id']==r['candidate_id'])
            f.write(json.dumps({**r,'source_record':source,'status':'PROVISIONAL_CROP_NOT_INSCRIPTION_OBSERVATION'},ensure_ascii=False,allow_nan=False)+'\n')
    viewer(output/'regions-review.html',region_queue,'regions')
    viewer(output/'candidates-review.html',crop_queue,'crops')
    dashboard(output,region_queue)
    result = {'status':'LOCALISATION_DEVELOPMENT_ONLY','training_approved':False,'screening_queue_sha256':summary['queue_sha256'],'screening_review_sha256':c.sha(review),'threshold_sha256':c.sha(output/'screening_threshold.json'),'profile':profile,'implementation_sha256':c.sha(__file__),'selection_seed':seed,'selected':len(selected),'selected_by_decision':dict(Counter(reviews[r['candidate_id']]['decision'] for r in selected)),'processed':len(region_queue),'issues':len(issues),'region_queue_sha256':c.sha(output/'region_queue.json'),'crop_queue_sha256':c.sha(output/'crop_queue.json'),'region_proposals':len(region_rows),'crop_proposals':len(crop_rows),'coarse_windows':sum(r['stage']=='region' for r in window_rows),'fine_windows':sum(r['stage']=='crop' for r in window_rows),'seconds':time.perf_counter()-started,'retrieval':retrieval.profile if retrieval else None,'egyptian_objects':list(egyptian_objects),'notes':['Full-image threshold is descriptive; crop heuristics use positive cosine margin and fixed NMS, not the full-image threshold.','Heatmaps average overlapping windows; colours scaled per image. Positive writing evidence is not a sign detector.','Fine windows are tentative crops; no claim of single-sign segmentation, no automatic labels or canonical observations.','Controls include high-margin negatives and randomly sampled negatives; this is the same development sample, not independent validation.','Review regions without seeing model overlays first; separate crop review. Catalogue dates/material may describe photographs or reproductions rather than the original inscription.','No test data or training approval.']}
    c.write_json(output/'summary.json',result)
    return result


def dashboard(output, rows):
    page = ['<!doctype html><meta charset="utf-8"><title>PictoGlyph · localisation</title><style>body{font:16px system-ui;background:#f1f0eb;color:#293e41;max-width:1200px;margin:auto;padding:20px}section{background:white;padding:16px;border-radius:8px;margin:12px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}img{width:100%;height:280px;object-fit:contain}a{color:#276775}</style><h1>PictoGlyph · localisation pilot</h1><p><a href="regions-review.html">Blind region review</a> · <a href="candidates-review.html">Candidate crop review</a></p><p>Complete the blind region annotations before inspecting this diagnostic page. Orange: positive mean writing margin; blue: negative. Colours use an individual scale for each image. No verified bounding boxes or identities.</p>']
    for r in rows:
        page.append(f'<section><h2>MET {html.escape(r["object_id"])}</h2><p>{html.escape(r["screening_review"])} · {len(r["regions"])} proposals · colour scale ±{r["heatmap_scale"]:.5f}</p><div class="pair"><img src="{r["preview"]}" alt="Original image"><img src="{r["heatmap"]}" alt="Window score heatmap"></div><p>Proposed rectangles (original-image coordinates): {html.escape(json.dumps(r["regions"]))}</p></section>')
    (output/'index.html').write_text(''.join(page),encoding='utf-8')


def viewer(path, rows, mode):
    # Blind region review contains no scores, predictions or screening labels.
    if mode == 'regions':
        rows = [{k:r[k] for k in ('candidate_id','object_id','image_sha256','width','height','preview')} for r in rows]
    payload = json.dumps(rows,ensure_ascii=True,allow_nan=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    page = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PictoGlyph · Review</title>
<style>body{font:16px system-ui;background:#f1f0eb;color:#293e41;margin:0}header{padding:18px;background:#293e41;color:white}main{max-width:1200px;margin:auto;padding:18px}section{padding:16px;background:white;border-radius:8px;margin:10px 0}.layout{display:grid;grid-template-columns:2fr 1fr;gap:12px}button,input,textarea,select{font:inherit;padding:10px;margin:5px 0}button{cursor:pointer;border:1px solid #718689;background:#f5f5f2;border-radius:6px;color:#293e41}button:disabled{opacity:.5}input,textarea,select{width:100%;box-sizing:border-box}svg{width:100%;max-height:70vh;touch-action:none;display:block}img{max-width:100%;max-height:70vh;object-fit:contain}#feedback{color:#8d4a22;min-height:2em}#status{font-weight:600}#actions{display:grid;gap:6px}pre{white-space:pre-wrap;overflow-wrap:anywhere}label{display:block;margin-top:10px}@media(max-width:800px){.layout{grid-template-columns:1fr}}</style>
<header><h1>PictoGlyph · __TITLE__</h1>Development review only · no automatic approval</header><main><section><button id="prev">Previous</button> <button id="next">Next</button> <button id="export">Export review CSV</button> <span id="progress"></span><p id="status" role="status"></p><p id="storage"></p></section><div class="layout"><section><h2 id="title"></h2><svg id="canvas" xmlns="http://www.w3.org/2000/svg" aria-label="Draw inscription rectangles"></svg><img id="crop" alt="Candidate crop"><p id="instruction"></p><button id="undo">Undo last box</button> <button id="clear">Clear boxes</button><details id="suggestions"><summary>Optional model suggestions — not verified identities</summary><pre id="ranked"></pre></details></section><section><label>Reviewer name (required)<input id="reviewer" required autocomplete="off"></label><div id="cropFields"><label>Script (if known)<input id="script"></label><label>Independent sign label (optional)<input id="label"></label></div><label>Notes<textarea id="notes" rows="4"></textarea></label><div id="actions"></div><p id="feedback" role="status"></p><p id="saved"></p></section></div></main>
<script type="application/json" id="payload">__DATA__</script><script>
'use strict';const el=id=>document.getElementById(id), q=JSON.parse(el('payload').textContent), mode='__MODE__', region=mode==='regions', idKey=region?'candidate_id':'proposal_id';
const key='pg-met-localisation-v1:__KEY__', fields=region?['candidate_id','object_id','image_sha256','reviewer','decision','boxes_json','notes']:['proposal_id','candidate_id','image_sha256','crop_sha256','reviewer','decision','script','label','notes'];
const options=region?[['REGIONS_MARKED','Save marked writing regions'],['NO_WRITING_VISIBLE','No visible writing'],['UNCERTAIN','Uncertain'],['NOT_REVIEWABLE','Not reviewable']]:[['SINGLE_SIGN','Single sign'],['MULTIPLE_SIGNS','Multiple signs'],['NOT_A_SIGN','Not a sign'],['UNCERTAIN','Uncertain'],['NOT_REVIEWABLE','Not reviewable']];
const ns='http://www.w3.org/2000/svg', reviews=new Map(), lookup=new Map(q.map(r=>[r[idKey],r]));let i=0,boxes=[],start=null,draft=null,ready=false,token=0,dirty=false;
function persist(){try{localStorage.setItem(key,JSON.stringify({reviewer:el('reviewer').value,index:i,reviews:[...reviews.values()],dirty}));el('storage').textContent='Progress saved in this browser; export CSV for the experiment.';}catch(e){el('storage').textContent='Browser storage unavailable; export before closing.';}}
function restore(){try{const x=JSON.parse(localStorage.getItem(key)||'null');if(!x)return;for(const r of x.reviews||[]){const a=lookup.get(r[idKey]);if(a&&a.image_sha256===r.image_sha256&&(!region?a.crop_sha256===r.crop_sha256:a.object_id===r.object_id)&&options.some(o=>o[0]===r.decision)&&typeof r.reviewer==='string'&&r.reviewer.trim())reviews.set(r[idKey],r);}el('reviewer').value=x.reviewer||'';if(Number.isInteger(x.index)&&x.index>=0&&x.index<q.length)i=x.index;dirty=!!x.dirty;}catch(e){}}
function update(){el('progress').textContent=`${q.length?i+1:0}/${q.length} · ${reviews.size} reviewed`;el('prev').disabled=i===0;el('next').disabled=i>=q.length-1;el('export').disabled=!reviews.size;el('saved').textContent=q.length&&reviews.has(q[i][idKey])?'Saved: '+reviews.get(q[i][idKey]).decision:'Not reviewed';for(const b of el('actions').children)b.disabled=!q.length;}
function shape(box, colour){const rect=document.createElementNS(ns,'rect');for(const [k,v] of Object.entries({x:box[0],y:box[1],width:box[2]-box[0],height:box[3]-box[1],stroke:colour,fill:'none','stroke-width':2,'vector-effect':'non-scaling-stroke'}))rect.setAttribute(k,v);rect.classList.add('mark');el('canvas').append(rect);}
function redraw(){for(const r of el('canvas').querySelectorAll('.mark'))r.remove();for(const b of boxes)shape(b,'#168e9a');if(draft)shape(draft,'#b86b26');}
function load(){ready=false;start=null;draft=null;el('feedback').textContent='';if(!q.length){el('title').textContent='No candidates';update();return;}const r=q[i],saved=reviews.get(r[idKey]);el('title').textContent=region?`Image ${i+1}`:`Crop ${i+1}`;el('notes').value=saved?.notes||'';el('script').value=saved?.script||'';el('label').value=saved?.label||'';boxes=region&&saved?JSON.parse(saved.boxes_json):[];const t=++token;el('status').textContent='Loading image…';const test=new Image();test.onload=()=>{if(t===token){ready=true;el('status').textContent='Image ready';}};test.onerror=()=>{if(t===token){el('status').textContent='Image unavailable; use Not reviewable.';}};if(region){const svg=el('canvas');svg.replaceChildren();svg.setAttribute('viewBox',`0 0 ${r.width} ${r.height}`);svg.style.aspectRatio=`${r.width}/${r.height}`;const im=document.createElementNS(ns,'image');im.setAttribute('width',r.width);im.setAttribute('height',r.height);im.setAttribute('href',r.preview);svg.append(im);redraw();}else{el('crop').src=r.preview;el('ranked').textContent=JSON.stringify(r.suggestions,null,2);el('suggestions').open=false;}test.src=r.preview;update();persist();}
function point(e){const svg=el('canvas'),matrix=svg.getScreenCTM();if(!matrix)return null;const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(matrix.inverse()),r=q[i];return [Math.round(Math.max(0,Math.min(r.width,p.x))),Math.round(Math.max(0,Math.min(r.height,p.y)))];}
function rectangle(a,b){return [Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.max(a[0],b[0]),Math.max(a[1],b[1])];}
el('canvas').addEventListener('pointerdown',e=>{if(!ready||!region||e.button!==0)return;start=point(e);if(start)el('canvas').setPointerCapture(e.pointerId);});el('canvas').addEventListener('pointermove',e=>{if(start){draft=rectangle(start,point(e));redraw();}});el('canvas').addEventListener('pointerup',e=>{if(!start)return;const b=rectangle(start,point(e));if(b[2]>b[0]&&b[3]>b[1])boxes.push(b);start=null;draft=null;redraw();});el('canvas').addEventListener('pointercancel',()=>{start=null;draft=null;redraw();});el('undo').onclick=()=>{boxes.pop();redraw();};el('clear').onclick=()=>{boxes=[];redraw();};
function save(decision){if(!q.length)return;const reviewer=el('reviewer').value.trim();if(!reviewer){el('feedback').textContent='Enter reviewer name first.';el('reviewer').focus();return;}if(!ready&&decision!=='NOT_REVIEWABLE'){el('feedback').textContent='Image has not loaded. No decision recorded.';return;}if(region&&((decision==='REGIONS_MARKED'&&!boxes.length)||(decision!=='REGIONS_MARKED'&&boxes.length))){el('feedback').textContent='Draw at least one rectangle for marked regions, or clear rectangles before another decision.';return;}const r=q[i],entry={candidate_id:r.candidate_id,image_sha256:r.image_sha256,reviewer,decision,notes:el('notes').value};if(region){entry.object_id=r.object_id;entry.boxes_json=JSON.stringify(boxes);}else{entry.proposal_id=r.proposal_id;entry.crop_sha256=r.crop_sha256;entry.script=el('script').value.trim();entry.label=decision==='SINGLE_SIGN'?el('label').value.trim():'';}reviews.set(r[idKey],entry);dirty=true;persist();if(i<q.length-1){i++;load();}else{update();el('feedback').textContent='Last candidate reached. Export CSV.';}}
for(const [id,label] of options){const b=document.createElement('button');b.type='button';b.textContent=label;b.dataset.decision=id;b.onclick=()=>save(id);el('actions').append(b);}el('reviewer').oninput=persist;el('prev').onclick=()=>{if(i>0){i--;load();}};el('next').onclick=()=>{if(i<q.length-1){i++;load();}};
el('export').onclick=()=>{if(!reviews.size)return;const quote=v=>'"'+String(v??'').replace(/"/g,'""')+'"',csv=[fields.map(quote).join(','),...[...reviews.values()].map(r=>fields.map(k=>quote(r[k])).join(','))].join('\r\n')+'\r\n';const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'})),a=document.createElement('a');a.href=url;a.download=region?'region_review.csv':'crop_review.csv';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);el('status').textContent=`CSV download requested for ${reviews.size} reviewed candidates. Save it in the experiment directory.`;dirty=false;persist();};window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue='';}});
for(const id of ['canvas','undo','clear'])el(id).style.display=region?'':'none';for(const id of ['crop','cropFields','suggestions'])el(id).style.display=region?'none':'';el('instruction').textContent=region?'Draw rectangles around complete visible writing regions, without consulting predicted regions or scores.':'Decide whether the crop is one sign, multiple signs or not a sign. Leave identity unknown if unsure.';restore();load();</script></html>'''
    page = page.replace('__TITLE__','Blind inscription-region review' if mode=='regions' else 'Candidate sign review').replace('__MODE__',mode).replace('__KEY__',s.digest([{k:v for k,v in r.items() if k!='preview'} for r in rows])).replace('__DATA__',payload)
    path.write_text(page,encoding='utf-8')


def evaluate_regions(batch, review, output):
    batch,review=Path(batch).resolve(strict=True),Path(review).resolve(strict=True)
    summary=read_json(batch/'summary.json')
    if c.sha(batch/'region_queue.json')!=summary['region_queue_sha256']:
        raise ValueError('Region queue checksum mismatch')
    rows=read_json(batch/'region_queue.json'); lookup={r['candidate_id']:r for r in rows}; seen=set(); details=[]
    for r in c.read_csv(review):
        cid=r['candidate_id']; original=lookup.get(cid)
        if original is None or cid in seen or any(r[k]!=original[k] for k in ('object_id','image_sha256')) or not r['reviewer'].strip() or r['decision'] not in ('REGIONS_MARKED','NO_WRITING_VISIBLE','UNCERTAIN','NOT_REVIEWABLE'):
            raise ValueError('Invalid region review')
        seen.add(cid); boxes=json.loads(r['boxes_json'])
        if not isinstance(boxes,list) or any(not isinstance(b,list) or len(b)!=4 or any(type(v)!=int for v in b) or not(0<=b[0]<b[2]<=original['width'] and 0<=b[1]<b[3]<=original['height']) for b in boxes) or bool(boxes)!=(r['decision']=='REGIONS_MARKED'):
            raise ValueError('Invalid reviewed rectangles')
        predictions=[p['bbox'] for p in original['regions']]; overlaps=[max((iou(b,p) for p in predictions),default=0.) for b in boxes]
        # Greedy one-to-one matching at each threshold; each proposal can match at most one annotation.
        pairs=sorted(((iou(b,p),j,k) for j,b in enumerate(boxes) for k,p in enumerate(predictions)),reverse=True)
        def matches(threshold):
            truth,pred=set(),set()
            for value,j,k in pairs:
                if value<threshold:break
                if j not in truth and k not in pred:truth.add(j);pred.add(k)
            return len(truth)
        details.append({'candidate_id':cid,'decision':r['decision'],'annotated_regions':len(boxes),'proposed_regions':len(predictions),'mean_best_iou':float(np.mean(overlaps)) if boxes else None,'matched_iou_25':matches(.25),'matched_iou_50':matches(.5)})
    if not details:raise ValueError('No region reviews')
    output=release.fresh(output,batch,review.parent)
    definite=[r for r in details if r['decision'] in ('REGIONS_MARKED','NO_WRITING_VISIBLE')]; n=sum(r['annotated_regions'] for r in definite); m=sum(r['proposed_regions'] for r in definite)
    negative=[r for r in definite if r['decision']=='NO_WRITING_VISIBLE']
    result={'status':'DESCRIPTIVE_REGION_REVIEW_ONLY','training_approved':False,'review_sha256':c.sha(review),'reviewed':len(details),'available':len(rows),'definite':len(definite),'annotated_regions':n,'proposed_regions':m,'recall_iou_25':sum(r['matched_iou_25'] for r in definite)/n if n else None,'recall_iou_50':sum(r['matched_iou_50'] for r in definite)/n if n else None,'precision_iou_50':sum(r['matched_iou_50'] for r in definite)/m if m else None,'negative_images':len(negative),'negative_images_with_proposals':sum(r['proposed_regions']>0 for r in negative),'note':'Greedy one-to-one box matching; partial reviews are descriptive, not independent evaluation. Uncertain/unreviewable excluded.'}
    s.write_csv(output/'region_evaluation.csv',list(details[0]),details);c.write_json(output/'summary.json',result);return result


def evaluate_crops(batch,review,output):
    batch,review=Path(batch).resolve(strict=True),Path(review).resolve(strict=True); summary=read_json(batch/'summary.json')
    if c.sha(batch/'crop_queue.json')!=summary['crop_queue_sha256']:raise ValueError('Crop queue checksum mismatch')
    rows=read_json(batch/'crop_queue.json');lookup={r['proposal_id']:r for r in rows};seen=set();joined=[]
    for r in c.read_csv(review):
        pid=r['proposal_id'];q=lookup.get(pid)
        if q is None or pid in seen or any(r[k]!=q[k] for k in ('candidate_id','image_sha256','crop_sha256')) or not r['reviewer'].strip() or r['decision'] not in ('SINGLE_SIGN','MULTIPLE_SIGNS','NOT_A_SIGN','UNCERTAIN','NOT_REVIEWABLE') or (r['label'].strip() and r['decision']!='SINGLE_SIGN'):
            raise ValueError('Invalid crop review')
        path=(batch/q['crop_path']).resolve(strict=True)
        if not path.is_relative_to(batch) or c.sha(path)!=q['crop_sha256']:raise ValueError('Crop checksum mismatch')
        seen.add(pid);joined.append({**q,'human_review':r,'training_approved':False})
    if not joined:raise ValueError('No crop reviews')
    output=release.fresh(output,batch,review.parent)
    with (output/'reviewed_proposals.jsonl').open('w',encoding='utf-8') as f:
        for r in joined:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    counts=Counter(r['human_review']['decision'] for r in joined);n=sum(counts[k] for k in ('SINGLE_SIGN','MULTIPLE_SIGNS','NOT_A_SIGN'))
    result={'status':'DESCRIPTIVE_CROP_REVIEW_ONLY','training_approved':False,'review_sha256':c.sha(review),'reviewed':len(joined),'available':len(rows),'decisions':dict(counts),'single_sign_fraction_definite':counts['SINGLE_SIGN']/n if n else None,'note':'Reviewed proposals only; not canonical InscriptionObservation records. Rights, artefact/inscription association, sign identity and historical assertions still require separate review. No retrieval accuracy reported because suggestions can be revealed.'}
    c.write_json(output/'summary.json',result);return result


def retrieve_reviewed_crops(batch, review, output, retrieval, batch_size=8):
    batch,review=Path(batch).resolve(strict=True),Path(review).resolve(strict=True)
    summary=read_json(batch/'summary.json')
    if c.sha(batch/'crop_queue.json')!=summary['crop_queue_sha256'] or batch_size<1:
        raise ValueError('Crop queue checksum or batch size mismatch')
    rows=read_json(batch/'crop_queue.json');lookup={r['proposal_id']:r for r in rows};selected=[];seen=set()
    for r in c.read_csv(review):
        q=lookup.get(r['proposal_id'])
        if q is None or r['proposal_id'] in seen or any(r[k]!=q[k] for k in ('candidate_id','image_sha256','crop_sha256')) or not r['reviewer'].strip() or r['decision'] not in ('SINGLE_SIGN','MULTIPLE_SIGNS','NOT_A_SIGN','UNCERTAIN','NOT_REVIEWABLE'):
            raise ValueError('Invalid crop review')
        seen.add(r['proposal_id'])
        if r['decision']=='SINGLE_SIGN' and r['script'].strip().casefold()=='egyptian hieroglyphs':
            path=(batch/q['crop_path']).resolve(strict=True)
            if not path.is_relative_to(batch) or c.sha(path)!=q['crop_sha256']:raise ValueError('Crop checksum mismatch')
            selected.append((q,r,path))
    if not selected:raise ValueError('No reviewed SINGLE_SIGN crops with script Egyptian hieroglyphs; no retrieval attempted')
    output=release.fresh(output,batch,review.parent);results=[]
    for offset in range(0,len(selected),batch_size):
        part=selected[offset:offset+batch_size];images=[]
        for q,r,path in part:
            with Image.open(path) as image:images.append(image.convert('RGB'))
        scores=retrieval(images)
        if len(scores)!=len(part):raise ValueError('Retrieval result count mismatch')
        for (q,r,path),suggestions in zip(part,scores):
            results.append({'proposal_id':q['proposal_id'],'candidate_id':q['candidate_id'],'crop_sha256':q['crop_sha256'],'reviewer':r['reviewer'],'reviewed_script':r['script'],'reviewer_label':r['label'],'suggestions':suggestions,'identity_status':'MODEL_SUGGESTED','training_approved':False})
    c.write_json(output/'ranked_candidates.json',results)
    s.write_csv(output/'ranked_candidates.csv',['proposal_id','candidate_id','crop_sha256','reviewer','reviewed_script','reviewer_label','suggestions','identity_status','training_approved'],[{**r,'suggestions':json.dumps(r['suggestions'])} for r in results])
    result={'status':'RETRIEVAL_PROPOSALS_ONLY','training_approved':False,'review_sha256':c.sha(review),'crop_queue_sha256':summary['crop_queue_sha256'],'retrieved':len(results),'profile':retrieval.profile,'note':'Closed-set retrieval on human-screened Egyptian sign crops. No new labels approved, no accuracy reported, no training.'}
    c.write_json(output/'summary.json',result);return result


def independent_screen(batch,localisation,output,encoder,limit=100,seed=2027,batch_size=8):
    batch,localisation=Path(batch).resolve(strict=True),Path(localisation).resolve(strict=True)
    summary,old=load_batch(batch); loc=read_json(localisation/'summary.json'); freeze_path=localisation/'screening_threshold.json'
    if c.sha(freeze_path)!=loc['threshold_sha256']:raise ValueError('Frozen threshold checksum mismatch')
    frozen=read_json(freeze_path)
    if frozen['development_queue_sha256']!=summary['queue_sha256'] or frozen['development_review_sha256']!=loc['screening_review_sha256'] or set(frozen['development_objects'])!={r['object_id'] for r in old} or set(frozen['development_image_hashes'])!={r['image_sha256'] for r in old}:raise ValueError('Frozen threshold development membership mismatch')
    profile={**encoder.profile,'batch_size':batch_size}
    if not comparable_profile(frozen['profile'],profile) or limit<1 or batch_size<1:raise ValueError('Screening profile or sample configuration mismatch')
    root=Path(summary['dataset_root']).resolve(strict=True); index_path=batch/'evidence_index.jsonl'
    if c.sha(index_path)!=summary['index_sha256']:raise ValueError('Evidence index checksum mismatch')
    excluded=set(frozen['development_objects']); old_hashes=set(frozen['development_image_hashes'])
    with index_path.open(encoding='utf-8') as f:index=[r for line in f if (r:=json.loads(line))['object_id'] not in excluded]
    chosen=s.select_sample(index,limit,seed);output=release.fresh(output,batch,localisation,root);queue=[];issues=[];embedded={};seen_hashes=set();duplicates=set()
    for start in range(0,len(chosen),batch_size):
        ready=[]
        for row in chosen[start:start+batch_size]:
            try:
                sha,im=s.verify_image(root,row)
                if sha in old_hashes:raise ValueError('Exact image duplicate of development')
                if sha in seen_hashes:
                    duplicates.add(sha)
                    raise ValueError('Exact image duplicate within new sample')
                seen_hashes.add(sha);ready.append((row,sha,im))
            except (ValueError,OSError,Image.DecompressionBombError) as exc:issues.append({'local_image_path':row['local_image_path'],'reason':str(exc)})
        if ready:
            values=np.asarray(encoder([r[2] for r in ready]),dtype=float);m=margins(values,len(ready));n=len(s.PROMPTS['writing'])
            for (row,sha,im),v,margin in zip(ready,values,m):
                cid=s.digest([row['object_id'],row['local_image_path'],sha,s.digest(profile)]);queue.append({**row,'candidate_id':cid,'image_sha256':sha,'preview':f'previews/{cid}.jpg','writing_cosine':float(v[:n].mean()),'no_writing_cosine':float(v[n:].mean()),'screening_margin':float(margin),'prompt_scores':v.tolist()});embedded[cid]=preview(im)
        print(f'Independent screening {min(start+batch_size,len(chosen))}/{len(chosen)}',flush=True)
    for row in queue:
        if row['image_sha256'] in duplicates:issues.append({'local_image_path':row['local_image_path'],'reason':'Exact image duplicate within new sample'})
    queue=[row for row in queue if row['image_sha256'] not in duplicates]
    c.write_json(output/'queue.json',queue);s.write_csv(output/'screening_issues.csv',['local_image_path','reason'],issues);s.write_csv(output/'screening_scores.csv',['candidate_id','object_id','department','image_sha256','screening_margin','catalogue_hint'],queue)
    result={'status':'ARTEFACT_ID_DISJOINT_SCREENING_VALIDATION','training_approved':False,'dataset_root':str(root),'sample_scored':len(queue),'sample_selected':len(chosen),'sample_seed':seed,'issues':len(issues),'queue_sha256':c.sha(output/'queue.json'),'profile':profile,'frozen_threshold_sha256':c.sha(freeze_path),'development_queue_sha256':summary['queue_sha256'],'note':'Separate stratified sample; excludes development object IDs and exact image hashes. Near duplicates or distinct catalogue IDs for the same physical object not independently checked. No threshold retuning.'}
    c.write_json(output/'summary.json',result);s.write_viewer(output,queue,embedded=embedded);return result


def validate_threshold(batch,review,localisation,output):
    batch,review,localisation=Path(batch).resolve(strict=True),Path(review).resolve(strict=True),Path(localisation).resolve(strict=True)
    summary,rows=load_batch(batch);loc=read_json(localisation/'summary.json');path=localisation/'screening_threshold.json';frozen=read_json(path)
    if summary['status']!='ARTEFACT_ID_DISJOINT_SCREENING_VALIDATION' or c.sha(path)!=summary['frozen_threshold_sha256'] or c.sha(path)!=loc['threshold_sha256'] or summary['development_queue_sha256']!=frozen['development_queue_sha256'] or not comparable_profile(frozen['profile'],summary['profile']) or {r['object_id'] for r in rows}&set(frozen['development_objects']) or {r['image_sha256'] for r in rows}&set(frozen['development_image_hashes']):raise ValueError('Invalid independent threshold evaluation')
    report,_=threshold_report(rows,load_reviews(rows,review),frozen=frozen['threshold']);output=release.fresh(output,batch,localisation,review.parent)
    result={'status':'FROZEN_THRESHOLD_VALIDATION','training_approved':False,'review_sha256':c.sha(review),'frozen_threshold_sha256':c.sha(path),**report,'note':'No retuning; artefact-ID and exact-byte disjoint sample, not a representative prevalence estimate.'};c.write_json(output/'summary.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('localise')
    for k in ('batch','review','output'):q.add_argument('--'+k,type=Path,required=True)
    q.add_argument('--device',default='cuda');q.add_argument('--batch-size',type=int,default=8);q.add_argument('--negatives',type=int,default=12);q.add_argument('--seed',type=int,default=2026);q.add_argument('--cache',type=Path);q.add_argument('--training',type=Path);q.add_argument('--egyptian-object',action='append',default=[])
    q=sub.add_parser('independent-screen')
    for k in ('batch','localisation','output'):q.add_argument('--'+k,type=Path,required=True)
    q.add_argument('--device',default='cuda');q.add_argument('--batch-size',type=int,default=8);q.add_argument('--limit',type=int,default=100);q.add_argument('--seed',type=int,default=2027)
    q=sub.add_parser('retrieve-crops')
    for k in ('batch','review','output','cache','training'):q.add_argument('--'+k,type=Path,required=True)
    q.add_argument('--device',default='cuda');q.add_argument('--batch-size',type=int,default=8)
    for name in ('evaluate-regions','evaluate-crops','validate-threshold'):
        q=sub.add_parser(name)
        for k in ('batch','review','output'):q.add_argument('--'+k,type=Path,required=True)
        if name=='validate-threshold':q.add_argument('--localisation',type=Path,required=True)
    a=p.parse_args()
    if a.command=='localise':
        if bool(a.cache)!=bool(a.training) or bool(a.cache)!=bool(a.egyptian_object):p.error('Provide --cache, --training and reviewed Egyptian --egyptian-object IDs together, or omit all three')
        encoder=s.SiglipScreenEncoder(a.device);retrieval=FrozenEgyptianRetrieval(a.cache,a.training,a.device,encoder.encoder) if a.cache else None
        result=localise(a.batch,a.review,a.output,encoder,a.negatives,a.seed,a.batch_size,retrieval,a.egyptian_object)
    elif a.command=='independent-screen':result=independent_screen(a.batch,a.localisation,a.output,s.SiglipScreenEncoder(a.device),a.limit,a.seed,a.batch_size)
    elif a.command=='retrieve-crops':
        encoder=s.SiglipScreenEncoder(a.device);retrieval=FrozenEgyptianRetrieval(a.cache,a.training,a.device,encoder.encoder)
        result=retrieve_reviewed_crops(a.batch,a.review,a.output,retrieval,a.batch_size)
    elif a.command=='evaluate-regions':result=evaluate_regions(a.batch,a.review,a.output)
    elif a.command=='evaluate-crops':result=evaluate_crops(a.batch,a.review,a.output)
    else:result=validate_threshold(a.batch,a.review,a.localisation,a.output)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
