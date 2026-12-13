"""Index existing MET evidence and screen a reproducible multiscript review sample."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import tempfile
import random
import re
import sqlite3
from collections import Counter, defaultdict, deque
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from . import pg_met_review as met
from . import pg_research_common as c
from . import pg_release as release

CATALOGUE = 'manifests/met-catalogue/MetObjects.csv'
MODEL = 'google/siglip2-base-patch16-naflex'
REVISION = 'b53b807d3a2d5e2b3911292f2d69e5341cdc064c'
PROMPTS = {
    'writing': ['a museum artefact with visible written characters', 'an ancient object with carved or engraved text', 'an artefact with a visible inscription or handwritten text', 'a surface bearing rows of written symbols'],
    'no_writing': ['a museum artefact without visible writing', 'a plain object with no inscription', 'a decorative pattern without written characters', 'a sculpture or vessel with no visible text'],
}
HINT = re.compile(r'\b(?:inscri\w*|hieroglyph\w*|cuneiform|calligraph\w*|manuscript\w*|papyrus|ostrac\w*|tablet\w*|epigraph\w*|writing|written|text|lettering|script)\b', re.I)
DECISIONS = ('WRITING_VISIBLE', 'NO_WRITING_VISIBLE', 'UNCERTAIN', 'NOT_REVIEWABLE')
REVIEW_FIELDS = ['candidate_id', 'object_id', 'image_sha256', 'reviewer', 'decision', 'notes']


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def load_index(root, previous):
    inventory = previous / 'image_inventory.csv'
    prior = json.loads((previous / 'summary.json').read_text())
    if prior['dataset_root'] != str(root) or c.sha(root / met.CATALOGUE) != prior['catalogue_sha256']:
        raise ValueError('Previous discovery root or screened catalogue changed')
    source_hash = c.sha(inventory)
    records = c.read_csv(inventory)
    if len(records) != prior['local_images'] or len({r['local_image_path'] for r in records}) != len(records):
        raise ValueError('Previous inventory count or path uniqueness mismatch')
    candidates, excluded = [], []
    for row in records:
        rel = Path(row['local_image_path'])
        if rel.is_absolute() or '..' in rel.parts or rel.parts[:2] != ('met-pilot', 'images') or 'test' in {p.lower() for p in rel.parts}:
            raise ValueError('Unsafe or reserved inventory path')
        key = met.object_id(row['object_ids'])
        evidence = json.loads(row['evidence'])
        if row['status'] not in {'NOT_SCREENED', 'CANDIDATE_ONLY'} or not key or not evidence or {e['object_id'] for e in evidence} != {key}:
            excluded.append({'local_image_path': str(rel), 'reason': row['status']})
            continue
        if not any(e['method'] in {'COMMONS_MET_DIRECTORY_SIDECAR_CANDIDATE', 'EXPLICIT_MANIFEST_RECORD'} for e in evidence):
            excluded.append({'local_image_path': str(rel), 'reason': 'FILENAME_ONLY'})
            continue
        candidates.append({'local_image_path': str(rel), 'object_id': key, 'evidence': evidence})
    keys = {row['object_id'] for row in candidates}
    cats = {}
    catalogue = root / CATALOGUE
    catalogue_hash = c.sha(catalogue)
    with catalogue.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'Object ID', 'Department', 'Title', 'Is Public Domain'} <= set(reader.fieldnames or []):
            raise ValueError('Unexpected full MET catalogue schema')
        for row in reader:
            key = met.object_id(row['Object ID'])
            if key not in keys:
                continue
            if key in cats:
                raise ValueError(f'Duplicate catalogue object {key}')
            cats[key] = row
    if c.sha(catalogue) != catalogue_hash or c.sha(inventory) != source_hash:
        raise ValueError('Input changed during indexing')
    index = []
    for row in candidates:
        meta = cats.get(row['object_id'])
        if meta is None:
            excluded.append({'local_image_path': row['local_image_path'], 'reason': 'ABSENT_FROM_FULL_CATALOGUE'})
            continue
        hint = bool(HINT.search(' '.join(str(meta.get(k) or '') for k in ('Title', 'Object Name', 'Tags', 'Classification'))))
        index.append({**row, 'department': meta['Department'] or 'Not recorded', 'title': meta['Title'], 'catalogue_public_domain': str(meta['Is Public Domain']).strip().lower() == 'true', 'catalogue_hint': hint, 'catalogue_metadata': meta, 'object_url': f"https://www.metmuseum.org/art/collection/search/{row['object_id']}", 'training_approved': False})
    return index, excluded, {'inventory_sha256': source_hash, 'full_catalogue_sha256': catalogue_hash, 'previous_summary_sha256': c.sha(previous / 'summary.json')}


def select_sample(index, limit, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in index:
        groups[row['object_id']].append(row)
    strata = defaultdict(list)
    for key in sorted(groups, key=int):
        rows = sorted(groups[key], key=lambda r: r['local_image_path'])
        selected = rng.choice(rows)
        strata[(selected['department'], selected['catalogue_hint'])].append(selected)
    for rows in strata.values():
        rng.shuffle(rows)
    chosen = []
    for key in sorted(strata):
        if key[0] == 'Egyptian Art':
            chosen.extend(strata[key])
    queues = deque(deque(strata[k]) for k in sorted(strata) if k[0] != 'Egyptian Art')
    while len(chosen) < limit and queues:
        queue = queues.popleft()
        chosen.append(queue.popleft())
        if queue:
            queues.append(queue)
    chosen = chosen[:limit]
    rng.shuffle(chosen)
    return chosen


class SiglipScreenEncoder:
    def __init__(self, device):
        import torch
        import transformers
        from .pg_image_augmentation import FrozenImageEncoder, normalise
        self.encoder = FrozenImageEncoder({'model': MODEL, 'revision': REVISION}, device)
        self.normalise = normalise
        self.profile = {'model': MODEL, 'revision': REVISION, 'device': str(self.encoder.device), 'hardware': torch.cuda.get_device_name(self.encoder.device) if self.encoder.device.type == 'cuda' else 'cpu', 'dtype': str(next(self.encoder.model.parameters()).dtype), 'torch': torch.__version__, 'transformers': transformers.__version__, 'numpy': np.__version__, 'pillow': Image.__version__, 'prompts': PROMPTS, 'text_padding': 'max_length', 'text_max_length': 64, 'image_encoder_sha256': c.sha(Path(__file__).with_name('pg_image_augmentation.py')), 'implementation_sha256': c.sha(__file__)}
        text = [prompt for prompts in PROMPTS.values() for prompt in prompts]
        inputs = self.encoder.processor(text=text, padding='max_length', max_length=64, truncation=True, return_tensors='pt')
        inputs = {k: v.to(self.encoder.device) for k, v in inputs.items() if k in ('input_ids', 'attention_mask')}
        with torch.inference_mode():
            features = self.encoder.model.get_text_features(**inputs)
            features = features if torch.is_tensor(features) else features.pooler_output
        self.text = self.normalise(features.float().cpu().numpy())

    def __call__(self, images):
        return self.encoder(images) @ self.text.T


def verify_image(root, row):
    path = root / row['local_image_path']
    if path.is_symlink() or path.resolve(strict=True) != path or not path.is_relative_to(root):
        raise ValueError('Unsafe source image path')
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if met.commons_layout(path, root):
        current, reserved = met.commons_links(path, root)
        recorded = [e for e in row['evidence'] if e['method'] == 'COMMONS_MET_DIRECTORY_SIDECAR_CANDIDATE']
        if reserved or len(recorded) != 1 or recorded[0] != current[0] or {e['object_id'] for e in current} != {row['object_id']}:
            raise ValueError('Commons association changed or reserved')
        met.verify_commons_evidence(root, row['evidence'], sha)
    for e in row['evidence']:
        if e['method'] == 'EXPLICIT_MANIFEST_RECORD':
            manifest = Path(e['manifest']).resolve(strict=True)
            if not manifest.is_relative_to(root) or c.sha(manifest) != e['manifest_sha256']:
                raise ValueError('Original association manifest changed')
    with Image.open(io.BytesIO(data)) as source:
        if source.getexif().get(274, 1) != 1:
            raise ValueError('Non-default EXIF orientation; review separately')
        image = source.convert('RGB')
    return sha, image


def screen(root, previous, output, cache, encoder, limit=100, seed=2026, batch_size=8):
    root, previous = Path(root).resolve(strict=True), Path(previous).resolve(strict=True)
    cache = Path(cache).resolve()
    output = Path(output).resolve()
    if limit < 1 or batch_size < 1 or cache.is_relative_to(root) or cache.is_relative_to(previous) or cache.is_relative_to(output) or output.is_relative_to(cache):
        raise ValueError('Invalid sample size, batch size or cache location')
    index, excluded, fingerprints = load_index(root, previous)
    if not index:
        raise ValueError('No usable catalogue candidates')
    chosen = select_sample(index, limit, seed)
    output = release.fresh(output, root, previous)
    (output / 'previews').mkdir()
    write_csv(output / 'sample_manifest.csv', ['object_id', 'department', 'local_image_path', 'catalogue_hint', 'catalogue_public_domain'], chosen)
    with (output / 'evidence_index.jsonl').open('x', encoding='utf-8') as stream:
        for row in index:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    write_csv(output / 'index_exclusions.csv', ['local_image_path', 'reason'], excluded)
    unique = {r['object_id']: r for r in index}
    coverage = []
    fields = ('Object Date', 'Object Begin Date', 'Object End Date', 'Period', 'Medium', 'Culture', 'Geography Type', 'Country', 'Region', 'City', 'Excavation')
    for department in sorted({r['department'] for r in unique.values()}):
        rows = [r for r in unique.values() if r['department'] == department]
        for field in fields:
            values = [str(r['catalogue_metadata'].get(field) or '').strip() for r in rows]
            values = [v for v in values if v and v.lower() not in {'unknown', 'n/a', 'none', 'null'}]
            coverage.append({'department': department, 'field': field, 'objects': len(rows), 'recorded': len(values), 'distinct': len(set(values))})
    write_csv(output / 'catalogue_coverage.csv', ['department', 'field', 'objects', 'recorded', 'distinct'], coverage)
    profile = {**encoder.profile, 'prompts': PROMPTS, 'batch_size': batch_size}
    profile_hash = digest(profile)
    cache.parent.mkdir(parents=True, exist_ok=True)
    queue, issues, hits = [], [], 0
    seen_hash = defaultdict(set)
    width = sum(map(len, PROMPTS.values()))
    with closing(sqlite3.connect(cache)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS met_screen_scores_v1 (profile TEXT NOT NULL, sha TEXT NOT NULL, scores TEXT NOT NULL, PRIMARY KEY(profile,sha))')
        for start in range(0, len(chosen), batch_size):
            ready, pending = [], []
            for row in chosen[start:start + batch_size]:
                try:
                    sha, image = verify_image(root, row)
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    issues.append({'local_image_path': row['local_image_path'], 'reason': str(exc)})
                    continue
                seen_hash[sha].add(row['object_id'])
                hit = db.execute('SELECT scores FROM met_screen_scores_v1 WHERE profile=? AND sha=?', (profile_hash, sha)).fetchone()
                item = [row, sha, image, np.array(json.loads(hit[0]), dtype=float) if hit else None]
                ready.append(item)
                if hit:
                    hits += 1
                else:
                    pending.append(item)
            if pending:
                scores = np.asarray(encoder([item[2] for item in pending]), dtype=float)
                if scores.shape != (len(pending), width) or not np.isfinite(scores).all() or np.abs(scores).max() > 1.0001:
                    raise ValueError('Invalid cosine screening scores')
                for item, score in zip(pending, scores):
                    item[3] = score
                    db.execute('INSERT OR REPLACE INTO met_screen_scores_v1 VALUES (?,?,?)', (profile_hash, item[1], json.dumps(score.tolist())))
                db.commit()
            for row, sha, image, score in ready:
                if score.shape != (width,) or not np.isfinite(score).all() or np.abs(score).max() > 1.0001:
                    raise ValueError('Invalid cached screening scores')
                cid = digest([row['object_id'], row['local_image_path'], sha, fingerprints['full_catalogue_sha256'], profile_hash])
                preview = f'previews/{cid}.jpg'
                image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                image.save(output / preview, quality=92)
                pos, neg = float(score[:len(PROMPTS['writing'])].mean()), float(score[len(PROMPTS['writing']):].mean())
                queue.append({**row, 'candidate_id': cid, 'image_sha256': sha, 'preview': preview, 'writing_cosine': pos, 'no_writing_cosine': neg, 'screening_margin': pos-neg, 'prompt_scores': score.tolist()})
            print(f'Screening {min(start + batch_size, len(chosen))}/{len(chosen)} · {len(queue)} scored · {hits} cache hits', flush=True)
    duplicates = {sha for sha, ids in seen_hash.items() if len(ids) > 1}
    for row in queue:
        if row['image_sha256'] in duplicates:
            issues.append({'local_image_path': row['local_image_path'], 'reason': 'Identical selected image bytes associated with different objects'})
    queue = [r for r in queue if r['image_sha256'] not in duplicates]
    write_csv(output / 'screening_issues.csv', ['local_image_path', 'reason'], issues)
    c.write_json(output / 'queue.json', queue)
    write_csv(output / 'screening_scores.csv', ['candidate_id', 'object_id', 'department', 'local_image_path', 'image_sha256', 'catalogue_hint', 'catalogue_public_domain', 'writing_cosine', 'no_writing_cosine', 'screening_margin'], sorted(queue, key=lambda r: -r['screening_margin']))
    summary = {'status': 'DEVELOPMENT_SCREENING_ONLY', 'training_approved': False, 'dataset_root': str(root), **fingerprints, 'index_sha256': c.sha(output / 'evidence_index.jsonl'), 'queue_sha256': c.sha(output / 'queue.json'), 'profile_sha256': profile_hash, 'profile': profile, 'indexed_images': len(index), 'indexed_objects': len(unique), 'catalogue_public_domain_objects': sum(r['catalogue_public_domain'] for r in unique.values()), 'department_objects': dict(Counter(r['department'] for r in unique.values())), 'department_images': dict(Counter(r['department'] for r in index)), 'excluded_inventory_rows': len(excluded), 'sample_seed': seed, 'sample_requested': limit, 'sample_selected': len(chosen), 'sample_scored': len(queue), 'sample_departments': dict(Counter(r['department'] for r in queue)), 'cache_hits': hits, 'issues': len(issues), 'notes': ['Catalogue joins are provisional; not all indexed images have been checksum verified.', 'Sample is department/hint stratified, one image per object, Egyptian objects first; not a prevalence estimate.', 'Rights and historical assertions are not independently verified. Review only; no training or test approval.', 'Cosine margins are uncalibrated screening scores, not probabilities or verified labels. No automatic acceptance or script identification.', 'Reserved exclusions are inherited from the previous discovery inventory; no independent cross-dataset leakage check performed.', 'Only selected images are decoded and verified; no new dataset images downloaded.']}
    c.write_json(output / 'summary.json', summary)
    write_viewer(output, queue)
    return summary


def evaluate(batch, review, output):
    batch, review = Path(batch).resolve(strict=True), Path(review).resolve(strict=True)
    summary = json.loads((batch / 'summary.json').read_text())
    if c.sha(batch / 'queue.json') != summary['queue_sha256']:
        raise ValueError('Screening queue fingerprint mismatch')
    queue = {r['candidate_id']: r for r in json.loads((batch / 'queue.json').read_text())}
    records = c.read_csv(review)
    seen, joined = set(), []
    for r in records:
        cid = r['candidate_id']
        q = queue.get(cid)
        if q is None or cid in seen or any(r[k] != q[k] for k in ('object_id', 'image_sha256')) or r['decision'] not in DECISIONS or not r['reviewer'].strip():
            raise ValueError('Unknown, duplicate, mismatched or incomplete review')
        seen.add(cid)
        joined.append({**r, 'department': q['department'], 'screening_margin': q['screening_margin']})
    if not joined:
        raise ValueError('No completed reviews')
    pos = [r['screening_margin'] for r in joined if r['decision'] == 'WRITING_VISIBLE']
    neg = [r['screening_margin'] for r in joined if r['decision'] == 'NO_WRITING_VISIBLE']
    auc = float(np.mean(np.asarray(pos)[:, None] > np.asarray(neg)[None, :]) + .5*np.mean(np.asarray(pos)[:, None] == np.asarray(neg)[None, :])) if pos and neg else None
    output = release.fresh(output, batch, Path(summary['dataset_root']))
    write_csv(output / 'reviewed_screening.csv', REVIEW_FIELDS + ['department', 'screening_margin'], joined)
    result = {'status': 'DESCRIPTIVE_SCREENING_REVIEW_ONLY', 'training_approved': False, 'queue_sha256': summary['queue_sha256'], 'review_sha256': c.sha(review), 'reviewed': len(joined), 'available': len(queue), 'decisions': dict(Counter(r['decision'] for r in joined)), 'reviewed_by_department': dict(Counter(r['department'] for r in joined)), 'roc_auc_on_definite_reviews': auc, 'positive': len(pos), 'negative': len(neg), 'note': 'Exploratory, stratified sample; uncertain and not-reviewable excluded from AUC. No threshold selected, no label or rights approval.'}
    c.write_json(output / 'summary.json', result)
    return result


VIEWER = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>PictoGlyph · inscription screening</title>
<style>body{font:16px system-ui;background:#f1f0eb;color:#293e41;margin:0}header{background:#293e41;color:white;padding:20px}main{max-width:1300px;margin:auto;padding:20px}.layout{display:grid;grid-template-columns:2fr 1fr;gap:18px}section{background:white;padding:16px;border-radius:8px;margin-bottom:12px}img{max-width:100%;max-height:70vh;object-fit:contain}button,input,textarea{font:inherit;padding:10px;margin:4px}button{cursor:pointer;border:1px solid #758b8e;background:#f7f8f6;border-radius:5px;color:#293e41}button:disabled{opacity:.45;cursor:not-allowed}textarea,input{box-sizing:border-box;width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}#decisions{display:grid;grid-template-columns:1fr 1fr}#decisions button[aria-pressed=true]{background:#293e41;color:white}#feedback{min-height:2.5em;color:#804b22}#reviewer:invalid{border:2px solid #a76b35}#saved{font-weight:600}#imageStatus{min-height:1.4em}#storageStatus{font-size:13px} @media(max-width:800px){.layout{grid-template-columns:1fr}}</style>
<header><h1>PictoGlyph · inscription screening</h1>Development review only · not training approval</header><main><section><button id="prev" type="button">← Previous</button><button id="next" type="button">Save &amp; next →</button><button id="export" type="button">Export screening review CSV</button><span id="progress"></span><p id="status" role="status"></p><p id="storageStatus"></p></section><div class="layout"><section><h2 id="title">Museum image</h2><p id="imageStatus" role="status"></p><img id="image" alt="Museum candidate"><details><summary>Show catalogue and model scores (optional)</summary><pre id="details"></pre><a id="source" target="_blank" rel="noopener noreferrer">Museum catalogue</a></details></section><section><label for="reviewer">Reviewer name (required)</label><input id="reviewer" required placeholder="Enter your name once" autocomplete="off"><label for="notes">Notes (optional)</label><textarea id="notes" rows="5"></textarea><p>Does the visible image contain writing? Do not infer from title, department or model scores.</p><div id="decisions"></div><small>1–4 select · Enter / → save and next · ← previous</small><p id="feedback" role="status" aria-live="polite"></p><p id="saved"></p><small>Use Not reviewable if the image is missing or unusable. Export before closing. This review does not verify the object association, rights or sign identity.</small></section></div></main>
<script type="application/json" id="payload">__DATA__</script>
<script>
'use strict';
const el=id=>document.getElementById(id);
const q=JSON.parse(el('payload').textContent);
const choices=['WRITING_VISIBLE','NO_WRITING_VISIBLE','UNCERTAIN','NOT_REVIEWABLE'];
const labels=['Writing visible','No writing visible','Uncertain','Not reviewable'];
const fields=['candidate_id','object_id','image_sha256','reviewer','decision','notes'];
const lookup=new Map(q.map(r=>[r.candidate_id,r]));
const reviews=new Map();
const storageKey='pictoglyph-screening-v2:__QUEUE_KEY__';
let i=0,dirty=false,ready=false,token=0,storageAvailable=true,selected=null;
function persist(){
  try{
    localStorage.setItem(storageKey,JSON.stringify({reviewer:el('reviewer').value,index:i,reviews:[...reviews.values()],dirty}));
    storageAvailable=true;el('storageStatus').textContent='Progress saved in this browser. Export CSV for the experiment.';return true;
  }catch(e){storageAvailable=false;el('storageStatus').textContent='Browser storage unavailable. Export CSV before closing or refreshing.';return false;}
}
function restore(){
  try{
    const value=JSON.parse(localStorage.getItem(storageKey)||'null');
    if(!value)return;
    for(const r of value.reviews||[]){const original=lookup.get(r.candidate_id);if(original&&r.object_id===original.object_id&&r.image_sha256===original.image_sha256&&choices.includes(r.decision)&&typeof r.reviewer==='string'&&r.reviewer.trim()&&typeof r.notes==='string')reviews.set(r.candidate_id,r);}
    if(typeof value.reviewer==='string')el('reviewer').value=value.reviewer;
    if(Number.isInteger(value.index)&&value.index>=0&&value.index<q.length)i=value.index;
    dirty=!!value.dirty;
  }catch(e){storageAvailable=false;}
}
for(const [j,choice] of choices.entries()){
  const b=document.createElement('button');b.type='button';b.textContent=`${j+1} · ${labels[j]}`;b.dataset.decision=choice;b.addEventListener('click',()=>select(choice));el('decisions').append(b);
}
function update(){
  el('progress').textContent=`${q.length?i+1:0}/${q.length} · ${reviews.size} reviewed`;
  el('prev').disabled=i===0;el('next').disabled=!q.length||!selected||(!ready&&selected!=='NOT_REVIEWABLE');el('export').disabled=!reviews.size;
  const saved=q.length?reviews.get(q[i].candidate_id):null;
  for(const b of el('decisions').children){b.disabled=!q.length;b.setAttribute('aria-pressed',String(selected===b.dataset.decision));}
  el('saved').textContent=saved?`Saved: ${labels[choices.indexOf(saved.decision)]}`:'Not reviewed';
}
function load(){
  if(!q.length){el('imageStatus').textContent='No image candidates in this batch.';update();return;}
  const r=q[i],saved=reviews.get(r.candidate_id);selected=saved?.decision||null;el('title').textContent=`Museum image ${i+1}`;
  el('details').parentElement.open=false;
  el('details').textContent=JSON.stringify({title:r.title,department:r.department,writing_cosine:r.writing_cosine,no_writing_cosine:r.no_writing_cosine,margin:r.screening_margin,metadata:r.catalogue_metadata,evidence:r.evidence},null,2);
  el('source').href=r.object_url;el('notes').value=saved?.notes||'';
  el('feedback').textContent='';ready=false;el('imageStatus').textContent='Loading preview…';
  const t=++token,old=el('image'),img=document.createElement('img');img.id='image';img.alt='Museum candidate';old.replaceWith(img);
  const loaded=()=>{if(t===token){ready=true;el('imageStatus').textContent='Image ready for review.';update();}};
  const failed=()=>{if(t===token){ready=false;el('imageStatus').textContent='Preview unavailable. Use the repaired viewer or select Not reviewable.';update();}};
  img.onload=loaded;img.onerror=failed;img.src=r.preview;
  if(img.complete){if(img.naturalWidth>0)loaded();else failed();}
  update();persist();
}
function select(decision){
  if(!q.length||!choices.includes(decision))return;
  selected=decision;el('feedback').textContent='';update();
}
function save(){
  if(!q.length)return;
  const decision=selected;
  if(!choices.includes(decision)){el('feedback').textContent='Choose a decision (1–4) first.';return;}
  const name=el('reviewer').value.trim();
  if(!name){el('feedback').textContent='Enter your reviewer name first, then choose a decision.';el('reviewer').focus();return;}
  if(!ready&&decision!=='NOT_REVIEWABLE'){el('feedback').textContent='The preview has not loaded. No decision recorded. Choose Not reviewable only if appropriate.';return;}
  const r=q[i];reviews.set(r.candidate_id,{candidate_id:r.candidate_id,object_id:r.object_id,image_sha256:r.image_sha256,reviewer:name,decision,notes:el('notes').value});dirty=true;
  if(!persist()){update();el('feedback').textContent='Browser storage failed. Export the CSV now; do not continue until storage is available.';return;}
  el('status').textContent=`Saved image ${i+1}: ${labels[choices.indexOf(decision)]}.`;
  if(i<q.length-1){i++;load();}else{update();persist();el('feedback').textContent='Last image reached. Export your review CSV.';}
}
el('reviewer').addEventListener('input',persist);
el('prev').addEventListener('click',()=>{if(i>0){i--;load();}});
el('next').addEventListener('click',save);
window.addEventListener('keydown',e=>{
  if(e.defaultPrevented||e.isComposing||e.ctrlKey||e.altKey||e.metaKey||e.shiftKey||e.target?.closest?.('input,textarea,select,[contenteditable],a,summary'))return;
  if(!['1','2','3','4','Enter','ArrowRight','ArrowLeft'].includes(e.key))return;
  e.preventDefault();if(e.repeat)return;
  if(/^[1-4]$/.test(e.key))select(choices[Number(e.key)-1]);
  else if(e.key==='ArrowLeft'){if(i>0){i--;load();}}
  else save();
});
el('export').addEventListener('click',()=>{
  if(!reviews.size)return;
  const quote=v=>'"'+String(v??'').replace(/"/g,'""')+'"';
  const csv=[fields.map(quote).join(','),...[...reviews.values()].map(r=>fields.map(k=>quote(r[k])).join(','))].join('\r\n')+'\r\n';
  const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'})),a=document.createElement('a');a.href=url;a.download='screening_review.csv';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);
  el('status').textContent=`CSV download requested for ${reviews.size} reviews. Check Downloads and save screening_review.csv in the experiment folder.`;dirty=false;persist();
});
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue='';}});
restore();load();
</script></html>
'''


def write_viewer(output, queue, filename='index.html', embedded=None):
    rows = [{**r, 'preview': embedded[r['candidate_id']]} for r in queue] if embedded is not None else queue
    payload = json.dumps(rows, ensure_ascii=True, allow_nan=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    html = VIEWER.replace('__QUEUE_KEY__', digest(queue)).replace('__DATA__', payload)
    (output / filename).write_text(html, encoding='utf-8')


def upgrade_viewer(batch, filename='index.html'):
    batch = Path(batch).resolve(strict=True)
    if filename not in ('index.html', 'review-fixed.html'):
        raise ValueError('Unsupported viewer filename')
    summary = json.loads((batch / 'summary.json').read_text(encoding='utf-8'))
    queue_path = batch / 'queue.json'
    if c.sha(queue_path) != summary['queue_sha256']:
        raise ValueError('Screening queue fingerprint mismatch')
    queue = json.loads(queue_path.read_text(encoding='utf-8'))
    if len(queue) != summary['sample_scored'] or len({r['candidate_id'] for r in queue}) != len(queue):
        raise ValueError('Invalid screening queue count or duplicate candidate')
    path = batch / filename
    original = path.read_bytes()
    old = original.decode('utf-8')
    match = re.search(r'<script type="application/json" id="payload">(.*?)</script>', old, re.S)
    key = 'pictoglyph-screening-v2:' + digest(queue)
    if match is None or key not in old:
        raise ValueError('Unrecognised viewer or review storage key; original unchanged')
    rows = json.loads(match.group(1))
    if len(rows) != len(queue):
        raise ValueError('Viewer membership mismatch')
    for row, expected in zip(rows, queue):
        if {**row, 'preview': expected['preview']} != expected:
            raise ValueError('Viewer membership or metadata mismatch')
        if row['preview'] != expected['preview'] and not row['preview'].startswith('data:image/jpeg;base64,'):
            raise ValueError('Unexpected preview reference')
    html = VIEWER.replace('__QUEUE_KEY__', digest(queue)).replace('__DATA__', match.group(1))
    backup = path.with_name(path.stem + '.before-keyboard.html')
    if not backup.exists():
        with backup.open('xb') as stream:
            stream.write(original)
    if path.read_bytes() != original or c.sha(queue_path) != summary['queue_sha256']:
        raise ValueError('Viewer or queue changed during upgrade')
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=batch, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(html)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return {'status': 'REVIEW_KEYBOARD_UPGRADED', 'images': len(queue), 'queue_sha256': summary['queue_sha256'], 'viewer': str(path), 'backup': str(backup)}


def repair_viewer(batch):
    batch = Path(batch).resolve(strict=True)
    summary = json.loads((batch / 'summary.json').read_text())
    queue_path = batch / 'queue.json'
    if c.sha(queue_path) != summary['queue_sha256']:
        raise ValueError('Screening queue fingerprint mismatch')
    queue = json.loads(queue_path.read_text())
    if len(queue) != summary['sample_scored'] or len({r['candidate_id'] for r in queue}) != len(queue):
        raise ValueError('Invalid screening queue count or duplicate candidate')
    root = Path(summary['dataset_root']).resolve(strict=True)
    if batch.is_relative_to(root):
        raise ValueError('Review output must remain outside the dataset root')
    embedded = {}
    for row in queue:
        sha, image = verify_image(root, row)
        if sha != row['image_sha256']:
            raise ValueError(f"Source image changed: {row['candidate_id']}")
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        stream = io.BytesIO()
        image.save(stream, format='JPEG', quality=92)
        embedded[row['candidate_id']] = 'data:image/jpeg;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')
    if c.sha(queue_path) != summary['queue_sha256']:
        raise ValueError('Screening queue changed during repair')
    write_viewer(batch, queue, filename='review-fixed.html', embedded=embedded)
    return {'status': 'REVIEW_VIEWER_REBUILT', 'images': len(queue), 'queue_sha256': summary['queue_sha256'], 'viewer': str(batch / 'review-fixed.html')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('screen')
    for name in ('root', 'previous', 'output', 'score-cache'):
        run.add_argument('--' + name, type=Path, required=True)
    run.add_argument('--device', default='cuda')
    run.add_argument('--limit', type=int, default=100)
    run.add_argument('--seed', type=int, default=2026)
    run.add_argument('--batch-size', type=int, default=8)
    assess = sub.add_parser('evaluate')
    for name in ('batch', 'review', 'output'):
        assess.add_argument('--' + name, type=Path, required=True)
    repair = sub.add_parser('repair-viewer')
    repair.add_argument('--batch', type=Path, required=True)
    upgrade = sub.add_parser('upgrade-viewer')
    upgrade.add_argument('--batch', type=Path, required=True)
    upgrade.add_argument('--filename', choices=('index.html', 'review-fixed.html'), default='index.html')
    args = parser.parse_args()
    if args.command == 'screen':
        result = screen(args.root, args.previous, args.output, args.score_cache, SiglipScreenEncoder(args.device), args.limit, args.seed, args.batch_size)
    elif args.command == 'evaluate':
        result = evaluate(args.batch, args.review, args.output)
    elif args.command == 'upgrade-viewer':
        result = upgrade_viewer(args.batch, args.filename)
    else:
        result = repair_viewer(args.batch)
    print(json.dumps(result, indent=2), flush=True)
    if args.command == 'screen':
        print(f'Open {args.output / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
