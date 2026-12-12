"""Prepare a local sign review queue and submit explicitly reviewed crops to PictoGlyph."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from . import pg_multiscript_explorer as ex

API='http://127.0.0.1:8080'


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False),encoding='utf-8')


def select(rows,per_collection,seed):
    groups=defaultdict(list)
    for row in rows:
        if row.get('content_granularity')=='SOURCE_TEXT_LINE_UNVERIFIED' or 'millers_better_pipeline.png' in row['path'].lower(): continue
        groups[row['collection']].append(row)
    rng=random.Random(seed)
    selected=[]
    for key in sorted(groups):
        records=sorted(groups[key],key=lambda r:r['record_id']); rng.shuffle(records); selected.extend(records[:per_collection])
    return selected


def prepare(runs,output,per_collection=20,seed=2026,collections=None):
    output=Path(output).resolve()
    rows,_,profile,sources,_=ex.load_runs(runs)
    if output.exists() or any(output.is_relative_to(Path(s['run'])) for s in sources) or any(output.is_relative_to(Path(r['source_root']).resolve()) for r in rows): raise ValueError('Fresh output outside input directories required')
    if not 1<=per_collection<=200: raise ValueError('Invalid collection limit')
    selected=select([r for r in rows if not collections or r['collection'] in collections],per_collection,seed)
    if not selected: raise ValueError('No eligible images in selected collections')
    output.mkdir(parents=True); (output/'images').mkdir()
    groups=defaultdict(list); issues=[]; records=[]
    for row in selected: groups[(row['source_root'],row['path'])].append(row)
    for (root,path),members in groups.items():
        received=set()
        try:
            for row,data in ex.source_images(ex.checked_path(root,path),members):
                received.add(row['record_id'])
                try:
                    if not data or len(data)>ex.MAX_BYTES or hashlib.sha256(data).hexdigest()!=row['image_sha256']: raise ValueError('Source checksum mismatch')
                    with Image.open(io.BytesIO(data)) as im:
                        if im.format not in ('PNG','JPEG') or im.width*im.height>25_000_000: raise ValueError('Only bounded PNG/JPEG supported by Java')
                        if (im.width,im.height)!=(row['width'],row['height']): raise ValueError('Dimensions changed')
                        im.load(); suffix='.png' if im.format=='PNG' else '.jpg'
                        # Normalised display raster retains original pixel orientation for bounding boxes.
                        preview='images/'+row['image_sha256']+'.preview.png'; im.convert('RGB').save(output/preview)
                    original='images/'+row['image_sha256']+suffix; (output/original).write_bytes(data)
                    records.append({**row,'review_image':preview,'original_image':original,'review_image_sha256':ex.digest(output/preview)})
                except (ValueError,OSError,Image.DecompressionBombError) as e: issues.append({'record_id':row['record_id'],'reason':str(e)})
        except Exception as e:
            issues.append({'path':path,'reason':str(e)})
        for row in members:
            if row['record_id'] not in received: issues.append({'record_id':row['record_id'],'reason':'IMAGE_NOT_RECOVERED'})
    records.sort(key=lambda r:(r['collection'],r['record_id']))
    manifest={'status':'REVIEW_QUEUE_NOT_TRAINING','profile':profile,'inputs':sources,'records':records,'issues':issues}
    write_json(output/'manifest.json',manifest)
    (output/'index.html').write_text(HTML.replace('__DATA__',ex.safe_json(records)).replace('__HASH__',ex.digest(output/'manifest.json')),encoding='utf-8')
    print(json.dumps({'selected':len(selected),'reviewable':len(records),'collections':dict(Counter(r['collection'] for r in records)),'issues':len(issues)},indent=2))
    return manifest


def api(path,payload=None):
    token=os.environ.get('PICTOGLYPH_RESEARCH_IMPORT_TOKEN')
    if not token: raise ValueError('Set research import token')
    request=urllib.request.Request(API+path,data=None if payload is None else json.dumps(payload,allow_nan=False).encode(),headers={'X-PictoGlyph-Import-Token':token,'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=300) as response: return json.load(response)


def validated(pack,review,require_permission=True):
    manifest=json.loads((pack/'manifest.json').read_text())
    if manifest['status']!='REVIEW_QUEUE_NOT_TRAINING' or review['manifestSha256']!=ex.digest(pack/'manifest.json'): raise ValueError('Review does not match queue')
    lookup={r['record_id']:r for r in manifest['records']}; seen=set(); output=[]
    for item in review['reviews']:
        key=item['recordId']
        if key in seen or key not in lookup: raise ValueError('Duplicate/unknown review ID')
        seen.add(key); row=lookup[key]
        if item['decision'] not in ('SINGLE_SIGN','MULTIPLE_SIGNS','IRRELEVANT','UNCERTAIN'): raise ValueError('Unknown review decision')
        if item['decision']!='SINGLE_SIGN': continue
        if not str(item.get('reviewer','')).strip() or (require_permission and (item.get('localResearchAllowed') is not True or not str(item.get('rightsEvidence','')).strip())): raise ValueError('Single-sign import requires reviewer and local research permission evidence')
        if not str(item.get('evidence','')).strip(): raise ValueError('Review evidence required')
        context=item.get('context',{}); context_evidence=item.get('contextEvidence','')
        if not isinstance(context,dict) or any(k not in ('style','material','region','period','site') or not isinstance(v,str) or not v.strip() or len(v)>1000 for k,v in context.items()) or (context and (not isinstance(context_evidence,str) or not context_evidence.strip() or len(context_evidence)>2000)): raise ValueError('Context requires allowed fields and source evidence')
        g=item['geometry']; x,y,w,h=(g[k] for k in ('x','y','width','height'))
        if any(type(v) is not int for v in (x,y,w,h)) or min(x,y)<0 or min(w,h)<1 or w*h>4_000_000 or x+w>row['width'] or y+h>row['height']: raise ValueError('Invalid crop')
        if ex.digest(ex.checked_path(pack,row['review_image']))!=row['review_image_sha256']: raise ValueError('Review preview changed')
        path=ex.checked_path(pack,row['original_image']); data=path.read_bytes()
        if len(data)>ex.MAX_BYTES or hashlib.sha256(data).hexdigest()!=row['image_sha256']: raise ValueError('Reviewed image changed')
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ('PNG','JPEG') or im.size!=(row['width'],row['height']): raise ValueError('Reviewed raster changed')
        output.append((row,item,path))
    return output


def stage(row,path,root):
    if row['kind']=='image':
        original=ex.checked_path(row['source_root'],row['path'])
        if original.is_relative_to(root) and ex.digest(original)==row['image_sha256']: return original
    folder=root/'observation-review-assets'; folder.mkdir(exist_ok=True)
    if folder.is_symlink() or folder.resolve()!=folder: raise ValueError('Unsafe staging folder')
    dest=folder/(row['image_sha256']+path.suffix)
    if dest.is_symlink(): raise ValueError('Unsafe staging file')
    if not dest.exists():
        with dest.open('xb') as f: f.write(path.read_bytes())
    if ex.digest(dest)!=row['image_sha256']: raise ValueError('Staged bytes differ')
    return dest


def submit(pack,review_file,root,execute=False,embed=False):
    pack,root=Path(pack).resolve(strict=True),Path(root).resolve(strict=True)
    review=json.loads(Path(review_file).read_text()); checked=validated(pack,review,require_permission=False)
    entries=[(row,item,path) for row,item,path in checked if item.get('localResearchAllowed') is True and isinstance(item.get('rightsEvidence'),str) and item['rightsEvidence'].strip()]
    pending=len(checked)-len(entries)
    if pending: print(f'{pending} single-sign reviews saved; pending local-use permission, excluded from import.',flush=True)
    if embed and not execute: raise ValueError('--embed requires --execute')
    if not execute:
        print(json.dumps({'mode':'DRY_RUN','reviewed_single_signs':len(checked),'eligible_for_import':len(entries),'pending_permission':pending,'collections':dict(Counter(r['collection'] for r,_,_ in entries))},indent=2)); return []
    results=[]
    for row,item,path in entries:
        dest=stage(row,path,root)
        source=ex.checked_path(row['source_root'],row['path'])
        raw={k:v for k,v in row.items() if k not in ('review_image','original_image','thumbnail','run','source_root')}
        payload={'sourcePath':str(dest),'sourceSha256':row['image_sha256'],'collection':row['collection'],'recordKey':hashlib.sha256(row['record_id'].encode()).hexdigest(),'sourceUrl':source.as_uri(),'rawEvidence':raw,'geometry':item['geometry'],'reviewer':item['reviewer'],'evidence':item['evidence'],'rightsEvidence':item['rightsEvidence'],'localResearchAllowed':True,'scriptKey':item.get('scriptKey') or None,'context':item.get('context',{}),'contextEvidence':item.get('contextEvidence','')}
        result=api('/research/observations/import-reviewed',payload); obs=result['observation']
        entry={'recordId':row['record_id'],'result':result}; results.append(entry)
        if embed: entry['embedding']=api(f"/research/observations/{obs['id']}/revisions/{obs['revision']}/embeddings",{'localResearchAllowed':True})
        print(json.dumps(entry,ensure_ascii=True),flush=True)
    return results


HTML='''<!doctype html><meta charset="utf-8"><title>PictoGlyph sign review</title><style>body{font:16px system-ui;background:#f5f7f6;color:#263d43;margin:24px}main{display:grid;grid-template-columns:1fr 1fr;gap:24px}section{background:white;border:1px solid #cbd7d6;padding:18px;border-radius:8px}canvas{max-width:100%;max-height:65vh;object-fit:contain;image-rendering:auto;border:1px solid #888;cursor:crosshair}input,select,textarea,button{font:inherit;margin:5px;padding:6px}input[type=number]{width:85px}textarea{width:90%;height:65px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}@media(max-width:850px){main{grid-template-columns:1fr}}</style><h1>PictoGlyph | Individual sign review</h1><p>Draw a box around ONE sign. Source labels are unverified. Do not import a whole inscription, manuscript, diagram or uncertain crop. Only use images permitted for local research.</p><label>Collection <select id="collection"></select></label><button id="prev">Previous</button><button id="next">Next</button><span id="count"></span><button id="download">Export reviews JSON</button><input type="file" id="restore" accept=".json"><main><section><canvas id="canvas"></canvas><p id="dims"></p><button id="whole">Use full image</button><div id="geometry"><label>X<input type="number" id="x" min="0"></label><label>Y<input type="number" id="y" min="0"></label><label>Width<input type="number" id="width" min="1"></label><label>Height<input type="number" id="height" min="1"></label></div></section><section><h2 id="title"></h2><label>Reviewer <input id="reviewer"></label><br><label>Decision <select id="decision"><option value="">Not reviewed</option><option>SINGLE_SIGN</option><option>MULTIPLE_SIGNS</option><option>IRRELEVANT</option><option>UNCERTAIN</option></select></label><p><label>Script key (optional, only if independently confirmed) <input id="script" placeholder="e.g. egyptian-hieroglyphic"></label></p><p>Review evidence</p><textarea id="evidence" placeholder="What is visible in the selected crop?"></textarea><p><label><input type="checkbox" id="allowed"> Local research processing permitted</label></p><textarea id="rights" placeholder="Licence or other basis for local processing (not training approval)"></textarea><details><summary>Optional contextual metadata (from source evidence)</summary><div id="context"></div><textarea id="contextEvidence" placeholder="Source citation or record reference for contextual fields"></textarea></details><button id="save">Save review</button><pre id="metadata"></pre></section></main><script type="application/json" id="data">__DATA__</script><script>
const rows=JSON.parse(document.getElementById('data').textContent), el=id=>document.getElementById(id), hash='__HASH__', reviews=new Map(), keys=['x','y','width','height']; const contextKeys=['style','material','region','period','site']; for(const k of contextKeys){let l=document.createElement('label'),input=document.createElement('input');l.textContent=k+' ';input.id='context-'+k;l.append(input);el('context').append(l,document.createElement('br'))}let ids=[],index=0,img=null,anchor=null,generation=0; const canvas=el('canvas'),ctx=canvas.getContext('2d');
function options(){for(const k of ['All',...new Set(rows.map(r=>r.collection))]){let o=document.createElement('option');o.value=o.textContent=k;el('collection').append(o)}}function filter(){ids=rows.map((r,i)=>i).filter(i=>el('collection').value==='All'||rows[i].collection===el('collection').value);index=0;show()}function active(){return rows[ids[index]]}function geom(){return Object.fromEntries(keys.map(k=>[k,Number(el(k).value)]))}function set(g){for(const k of keys)el(k).value=g[k];draw()}function draw(){if(!img)return;ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(img,0,0);let g=geom();ctx.strokeStyle='#e34235';ctx.lineWidth=Math.max(1,canvas.width/300);ctx.strokeRect(g.x,g.y,g.width,g.height)}function show(){let r=active();if(!r){el('count').textContent='No images';return}let t=++generation;img=null;canvas.width=r.width;canvas.height=r.height;let v=reviews.get(r.record_id);el('title').textContent=r.collection;el('count').textContent=`${index+1}/${ids.length} | ${reviews.size} reviewed`;el('dims').textContent=`${r.width} × ${r.height} source pixels`;el('metadata').textContent=JSON.stringify(r,null,2);el('decision').value=v?.decision||'';el('script').value=v?.scriptKey||'';for(const k of contextKeys)el('context-'+k).value=v?.context?.[k]||'';el('contextEvidence').value=v?.contextEvidence||'';el('evidence').value=v?.evidence||'';el('rights').value=v?.rightsEvidence||'';el('allowed').checked=v?.localResearchAllowed||false;if(v)el('reviewer').value=v.reviewer;set(v?.geometry||{x:0,y:0,width:r.width,height:r.height});let next=new Image();next.onload=()=>{if(t===generation){img=next;draw()}};next.src=r.review_image}function point(e){const b=canvas.getBoundingClientRect();return [Math.max(0,Math.min(canvas.width,Math.round((e.clientX-b.left)*canvas.width/b.width))),Math.max(0,Math.min(canvas.height,Math.round((e.clientY-b.top)*canvas.height/b.height)))]}canvas.onpointerdown=e=>{if(!img)return;anchor=point(e);canvas.setPointerCapture(e.pointerId)};canvas.onpointermove=e=>{if(!anchor)return;let [x,y]=point(e);set({x:Math.min(x,anchor[0]),y:Math.min(y,anchor[1]),width:Math.max(1,Math.abs(x-anchor[0])),height:Math.max(1,Math.abs(y-anchor[1]))})};canvas.onpointerup=()=>anchor=null;canvas.onpointercancel=()=>anchor=null;keys.forEach(k=>el(k).oninput=draw);el('whole').onclick=()=>{let r=active();if(r)set({x:0,y:0,width:r.width,height:r.height})};el('save').onclick=()=>{let r=active();if(!r)return;let decision=el('decision').value,reviewer=el('reviewer').value.trim(),evidence=el('evidence').value.trim(),rightsEvidence=el('rights').value.trim(),localResearchAllowed=el('allowed').checked,g=geom();if(!decision||!reviewer||!evidence)return alert('Decision, reviewer and evidence required');if(decision==='SINGLE_SIGN'&&(!img||!localResearchAllowed||!rightsEvidence||keys.some(k=>!Number.isInteger(g[k]))||g.x<0||g.y<0||g.width<1||g.height<1||g.x+g.width>r.width||g.y+g.height>r.height||g.width*g.height>4000000))return alert('Valid crop and local-use evidence required');const context=Object.fromEntries(contextKeys.map(k=>[k,el('context-'+k).value.trim()]).filter(([k,v])=>v)),contextEvidence=el('contextEvidence').value.trim();if(Object.keys(context).length&&!contextEvidence)return alert('Context needs a source reference');reviews.set(r.record_id,{recordId:r.record_id,decision,reviewer,evidence,rightsEvidence,localResearchAllowed,scriptKey:el('script').value.trim(),context,contextEvidence,geometry:g});el('count').textContent=`${index+1}/${ids.length} | ${reviews.size} reviewed`;};el('prev').onclick=()=>{index=Math.max(0,index-1);show()};el('next').onclick=()=>{index=Math.min(ids.length-1,index+1);show()};el('collection').onchange=filter;el('download').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({manifestSha256:hash,reviews:[...reviews.values()]},null,2)],{type:'application/json'}));a.download='reviews.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};el('restore').onchange=async()=>{try{let r=JSON.parse(await el('restore').files[0].text());if(r.manifestSha256!==hash)throw Error('Wrong queue');for(const v of r.reviews)if(rows.some(x=>x.record_id===v.recordId))reviews.set(v.recordId,v);show()}catch(e){alert(e.message)}};options();filter();
</script>'''


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('prepare'); a.add_argument('--run',action='append',type=Path,required=True); a.add_argument('--output',type=Path,required=True); a.add_argument('--per-collection',type=int,default=20); a.add_argument('--seed',type=int,default=2026); a.add_argument('--collection',action='append'); a.add_argument('--local-research-allowed',action='store_true',required=True)
    b=sub.add_parser('import'); b.add_argument('--pack',type=Path,required=True); b.add_argument('--reviews',type=Path,required=True); b.add_argument('--root',type=Path,required=True); b.add_argument('--execute',action='store_true'); b.add_argument('--embed',action='store_true')
    args=p.parse_args()
    if args.action=='prepare': prepare(args.run,args.output,args.per_collection,args.seed,args.collection)
    else: submit(args.pack,args.reviews,args.root,args.execute,args.embed)

if __name__=='__main__': main()
