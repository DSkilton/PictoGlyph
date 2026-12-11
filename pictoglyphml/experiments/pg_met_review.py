"""Find local MET image association candidates and stage explicitly reviewed sign crops."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from . import pg_metadata_enrichment as m
from . import pg_observations as o
from . import pg_release as r
from . import pg_research_common as c

CATALOGUE = 'manifests/met-catalogue-v2/met-candidates.jsonl'
MANIFEST_DIRS = ('met-pilot', 'manifests/met-bulk', 'manifests/api-preview', 'manifests/source-list-pilot')
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp'}
PATH_KEYS = {'localimagepath', 'localpath', 'imagepath', 'filepath', 'downloadpath', 'destinationpath', 'relativepath', 'filename', 'localfile', 'path'}
ID_KEYS = {'objectid', 'metobjectid'}
URL_KEYS = {'objecturl', 'sourceurl', 'recordurl', 'url'}
PARTITION_KEYS = {'partition', 'split', 'sourcesplit'}
REVIEW_FIELDS = ['candidate_id', 'object_id', 'title', 'object_url', 'accession', 'local_image_path', 'image_sha256', 'inscription_id', 'reviewer', 'association_evidence', 'rights_evidence', 'regions_json', 'association_confirmed', 'rights_confirmed', 'regions_confirmed']


def normalized(name):
    return re.sub(r'[^a-z0-9]', '', str(name).lower())


def object_id(value):
    value = str(value).strip()
    return str(int(value)) if re.fullmatch(r'[0-9]{1,10}', value) and int(value) > 0 else None


def met_url_id(value):
    match = re.fullmatch(r'https?://(?:www\.)?metmuseum\.org/art/collection/search/([0-9]+)(?:[/?#].*)?', str(value).strip(), re.I)
    if not match:
        match = re.fullmatch(r'https?://collectionapi\.metmuseum\.org/public/collection/v1/objects/([0-9]+)(?:[?#].*)?', str(value).strip(), re.I)
    return object_id(match[1]) if match else None


def catalogue(root):
    path = root / CATALOGUE
    records = {}
    for record in r.jsonl(path):
        if record.get('metadata', {}).get('Department') != 'Egyptian Art' or record.get('publicDomainReportedByCsv') is not True:
            continue
        key = object_id(record.get('objectId'))
        if key is None or key in records:
            raise ValueError('Invalid or repeated screened MET object ID')
        records[key] = record
    if not records:
        raise ValueError('No screened MET objects')
    return records, c.sha(path)


def local_images(base):
    paths = []
    for p in sorted(base.rglob('*')):
        if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file() and not p.is_symlink():
            resolved = p.resolve()
            if resolved.is_relative_to(base) and 'test' not in {v.lower() for v in resolved.relative_to(base).parts[:-1]}:
                paths.append(resolved)
    return sorted(set(paths))


def iter_dicts(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            if isinstance(child, (dict, list)):
                yield from iter_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_dicts(child)


def records_from(path):
    if path.suffix.lower() == '.csv':
        yield from c.read_csv(path)
    elif path.suffix.lower() == '.jsonl':
        for value in r.jsonl(path):
            yield from iter_dicts(value)
    elif path.suffix.lower() == '.json':
        yield from iter_dicts(json.loads(path.read_text(encoding='utf-8-sig')))


def resolve_path(value, manifest, root, base, images):
    if not isinstance(value, str) or not value.strip() or '://' in value:
        return None
    # Accept WSL paths and unambiguous relative paths only. Do not guess a Windows drive mapping.
    p = Path(value.strip())
    if p.suffix.lower() not in IMAGE_SUFFIXES:
        return None
    found = {x.resolve() for x in (p,)} if p.is_absolute() else {x.resolve() for x in (manifest.parent / p, root / p, base / p)}
    found &= images
    return next(iter(found)) if len(found) == 1 else None


def scan_manifests(root, base, images, manifests, max_bytes):
    paths = set()
    for folder in MANIFEST_DIRS:
        paths.update(p.resolve() for p in (root / folder).rglob('*') if p.is_file() and p.suffix.lower() in {'.csv', '.json', '.jsonl'} and p.resolve().is_relative_to(root))
    for p in manifests:
        p = Path(p).resolve(strict=True)
        if not p.is_file() or not p.is_relative_to(root) or p.suffix.lower() not in {'.csv', '.json', '.jsonl'}:
            raise ValueError('Extra manifests must be CSV/JSON/JSONL files inside the dataset root')
        paths.add(p)
    links, report, reserved = defaultdict(list), [], set()
    for path in sorted(paths):
        if path.stat().st_size > max_bytes:
            report.append({'path': str(path), 'status': 'SIZE_LIMIT', 'records': 0, 'matched_records': 0, 'keys': '', 'sha256': ''})
            continue
        keys, count, found = Counter(), 0, []
        held = set()
        try:
            for i, rec in enumerate(records_from(path)):
                count += 1
                keys.update(str(k) for k in rec)
                pairs = [(normalized(k), v) for k, v in rec.items()]
                ids = {object_id(v) for k, v in pairs if k in ID_KEYS and str(v).strip()}
                ids |= {met_url_id(v) for k, v in pairs if k in URL_KEYS}
                ids.discard(None)
                candidates = {resolve_path(v, path, root, base, images) for k, v in pairs if k in PATH_KEYS}
                candidates.discard(None)
                if any(k in PARTITION_KEYS and str(v).strip().lower() in {'test', 'heldout', 'held-out', 'reserved_test'} for k, v in pairs):
                    held.update(candidates)
                    continue
                if len(ids) == 1 and len(candidates) == 1:
                    found.append((next(iter(candidates)), next(iter(ids)), i))
                elif ids and candidates:
                    # Preserve competing explicit IDs as conflicts, never resolve them automatically.
                    for candidate in candidates:
                        for key in ids:
                            found.append((candidate, key, i))
            digest = c.sha(path)
        except (ValueError, OSError, UnicodeError, csv.Error, RecursionError) as exc:
            report.append({'path': str(path), 'status': 'PARSE_ERROR: ' + str(exc)[:180], 'records': count, 'matched_records': 0, 'keys': json.dumps(sorted(keys)), 'sha256': ''})
            continue
        reserved.update(held)
        for candidate, key, index in found:
            links[candidate].append({'object_id': key, 'method': 'EXPLICIT_MANIFEST_RECORD', 'manifest': str(path), 'manifest_sha256': digest, 'record_index': index})
        report.append({'path': str(path), 'status': 'SCANNED', 'records': count, 'matched_records': len(found), 'keys': json.dumps(sorted(keys)), 'sha256': digest})
    return links, report, reserved


def filename_links(path, records, accessions):
    stem = path.stem.strip()
    result = []
    match = re.fullmatch(r'(?:met[-_ ]?)?([0-9]{1,10})', stem, re.I)
    if match and object_id(match[1]) in records:
        result.append({'object_id': object_id(match[1]), 'method': 'EXACT_FILENAME_ID_CANDIDATE'})
    # Wikimedia files sometimes end in an explicit MET accession token. Do not match substrings of arbitrary numbers.
    accession = re.fullmatch(r'(?:.*\bMET[ _-]+)?([0-9]+(?:\.[0-9A-Za-z]+)+)', stem, re.I)
    if accession:
        keys = accessions.get(accession[1].casefold(), set())
        if len(keys) == 1:
            result.append({'object_id': next(iter(keys)), 'method': 'UNIQUE_ACCESSION_FILENAME_CANDIDATE'})
    return result


def commons_layout(path, root):
    parts = path.relative_to(root).parts
    return parts[:3] == ('met-pilot', 'images', 'commons-met')


def commons_links(path, root):
    """Recognise the recorded downloader layout, not arbitrary numeric directories."""
    parts = path.relative_to(root).parts
    if len(parts) != 5 or not object_id(parts[3]) or not object_id(path.stem):
        raise ValueError('Unexpected Commons MET image layout')
    key, page = object_id(parts[3]), object_id(path.stem)
    sidecar = path.with_suffix('.json')
    if sidecar.is_symlink() or not sidecar.is_file() or not sidecar.resolve().is_relative_to(root):
        raise ValueError('Missing or unsafe Commons sidecar')
    raw = sidecar.read_bytes()
    rec = json.loads(raw)
    if not isinstance(rec, dict) or object_id(rec.get('pageid')) != page:
        raise ValueError('Commons sidecar page ID mismatch')
    digest = rec.get('sha256')
    if not isinstance(digest, str) or not re.fullmatch(r'[a-fA-F0-9]{64}', digest):
        raise ValueError('Missing or invalid Commons image SHA-256')
    pairs = [(normalized(k), v) for k, v in rec.items()]
    ids = {object_id(v) for k, v in pairs if k in ID_KEYS} | {met_url_id(v) for k, v in pairs if k in URL_KEYS}
    ids.discard(None)
    evidence = {'object_id': key, 'method': 'COMMONS_MET_DIRECTORY_SIDECAR_CANDIDATE', 'commons_page_id': page, 'sidecar': str(sidecar.relative_to(root)), 'sidecar_sha256': hashlib.sha256(raw).hexdigest(), 'recorded_image_sha256': digest.lower(), 'commons_metadata': rec}
    links = [evidence] + [{'object_id': other, 'method': 'COMMONS_SIDECAR_EXPLICIT_ID', 'sidecar': evidence['sidecar'], 'sidecar_sha256': evidence['sidecar_sha256']} for other in sorted(ids - {key})]
    reserved = any(k in PARTITION_KEYS and str(v).strip().lower() in {'test', 'heldout', 'held-out', 'reserved_test'} for k, v in pairs)
    return links, reserved


def verify_commons_evidence(root, evidence, digest):
    for item in evidence:
        if item['method'] != 'COMMONS_MET_DIRECTORY_SIDECAR_CANDIDATE':
            continue
        sidecar = root / item['sidecar']
        if sidecar.is_symlink() or not sidecar.resolve().is_relative_to(root) or c.sha(sidecar) != item['sidecar_sha256']:
            raise ValueError('Commons sidecar changed since discovery')
        if digest != item['recorded_image_sha256']:
            raise ValueError('Image SHA-256 differs from Commons download sidecar')


def priority(record, evidence):
    title = str(record['metadata'].get('Title', '')).lower()
    hint = bool(re.search(r'\b(?:inscri\w*|hieroglyph\w*|stela\w*|papyrus|ostracon|shabti|ushabti|relief|tablet)\b', title))
    return (not any(e['method'] == 'EXPLICIT_MANIFEST_RECORD' for e in evidence), not hint)


def prepare(root, image_dir, output, limit=24, offset=0, manifests=(), max_manifest_mb=32):
    root = Path(root).resolve(strict=True)
    base = Path(image_dir).resolve(strict=True)
    if not base.is_dir() or not base.is_relative_to(root):
        raise ValueError('Image directory must be inside dataset root')
    if limit < 1 or offset < 0 or max_manifest_mb < 1:
        raise ValueError('Invalid review limit, offset or manifest size limit')
    cats, cat_hash = catalogue(root)
    paths = local_images(base)
    explicit, manifest_report, reserved = scan_manifests(root, base, set(paths), manifests, max_manifest_mb * 1024 * 1024)
    accessions = defaultdict(set)
    for key, record in cats.items():
        accession = m.clean(record['metadata'].get('Object Number'))
        if accession:
            accessions[accession.casefold()].add(key)
    inventory, candidates = [], []
    for path in paths:
        evidence = list(explicit.get(path, []))
        sidecar_error, sidecar_reserved = '', False
        if commons_layout(path, root):
            try:
                links, sidecar_reserved = commons_links(path, root)
                evidence.extend(links)
            except (ValueError, OSError, UnicodeError) as exc:
                sidecar_error = str(exc)
        else:
            evidence.extend(filename_links(path, cats, accessions))
        ids = {e['object_id'] for e in evidence}
        key = next(iter(ids)) if len(ids) == 1 else None
        status = 'RESERVED_EXCLUDED' if path in reserved or sidecar_reserved else 'CONFLICT' if len(ids) > 1 else 'INVALID_COMMONS_SIDECAR' if sidecar_error else 'UNMATCHED' if not ids else 'NOT_SCREENED' if key not in cats else 'CANDIDATE_ONLY'
        inventory.append({'local_image_path': str(path.relative_to(root)), 'status': status, 'object_ids': ';'.join(sorted(ids)), 'evidence': json.dumps(evidence, ensure_ascii=False), 'issue': sidecar_error})
        if status == 'CANDIDATE_ONLY':
            candidates.append((priority(cats[key], evidence), key, path, evidence))
    candidates.sort(key=lambda x: (x[0], int(x[1]), str(x[2])))
    # A single image per object for the initial review batch; avoids spending all review time on one artefact.
    seen = set()
    unique = []
    for item in candidates:
        if item[1] not in seen:
            unique.append(item)
            seen.add(item[1])
    output = r.fresh(output, root)
    (output / 'previews').mkdir()
    queue, issues = [], []
    for _, key, path, evidence in unique[offset:offset + limit]:
        try:
            digest = c.sha(path)
            verify_commons_evidence(root, evidence, digest)
            with Image.open(path) as source:
                if source.getexif().get(274, 1) != 1:
                    raise ValueError('Non-default EXIF orientation; review separately')
                width, height = source.size
                if width < 1 or height < 1:
                    raise ValueError('Invalid image dimensions')
                preview = source.convert('RGB')
                preview.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
            if c.sha(path) != digest:
                raise ValueError('Image changed during inspection')
            record = cats[key]
            meta = record['metadata']
            cid = o.digest([key, str(path.relative_to(root)), digest, cat_hash])
            filename = 'previews/' + cid + '.jpg'
            preview.save(output / filename, quality=92)
            queue.append({'candidate_id': cid, 'object_id': key, 'title': str(meta.get('Title') or ''), 'object_url': f'https://www.metmuseum.org/art/collection/search/{key}', 'accession': str(meta.get('Object Number') or ''), 'local_image_path': str(path.relative_to(root)), 'image_sha256': digest, 'width': width, 'height': height, 'preview': filename, 'catalogue_metadata': meta, 'evidence': evidence, 'status': 'CANDIDATE_ONLY', 'training_approved': False})
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            issues.append({'path': str(path.relative_to(root)), 'object_id': key, 'reason': str(exc)})
    by_hash = defaultdict(set)
    for row in queue:
        by_hash[row['image_sha256']].add(row['object_id'])
    bad = {key for key, values in by_hash.items() if len(values) > 1}
    for row in queue:
        if row['image_sha256'] in bad:
            issues.append({'path': row['local_image_path'], 'object_id': row['object_id'], 'reason': 'Identical image bytes linked to different objects in selected batch'})
    queue = [row for row in queue if row['image_sha256'] not in bad]
    m.csv_out(output / 'image_inventory.csv', ['local_image_path', 'status', 'object_ids', 'evidence', 'issue'], inventory)
    m.csv_out(output / 'manifest_scan.csv', ['path', 'status', 'records', 'matched_records', 'keys', 'sha256'], manifest_report)
    m.csv_out(output / 'issues.csv', ['path', 'object_id', 'reason'], issues)
    c.write_json(output / 'queue.json', queue)
    # Empty review template: cannot accidentally import unreviewed local paths.
    m.csv_out(output / 'museum_review_template.csv', REVIEW_FIELDS, [])
    summary = {'status': 'CANDIDATE_REVIEW_ONLY', 'training_approved': False, 'dataset_root': str(root), 'image_root': str(base), 'catalogue_sha256': cat_hash, 'queue_sha256': c.sha(output / 'queue.json'), 'implementation_sha256': c.sha(__file__), 'screened_catalogue_objects': len(cats), 'local_images': len(paths), 'image_status_counts': dict(Counter(row['status'] for row in inventory)), 'candidate_objects': len(unique), 'review_offset': offset, 'review_limit': limit, 'review_images': len(queue), 'review_issues': len(issues), 'candidate_methods': dict(Counter(e['method'] for row in queue for e in row['evidence'])), 'metadata_coverage_selected_catalogue_only': {field: sum(bool(m.clean(row['catalogue_metadata'].get(field))) for row in queue) for field in ('Object Date', 'Period', 'Medium', 'Culture', 'Geography Type', 'Country', 'Region', 'City', 'Excavation')}, 'notes': ['All associations are candidates; exact manifest paths are not independent authentication.', 'Commons MET parent directory is a candidate object ID; filename is a Commons page ID, not a MET object ID. Matching sidecar page ID and selected image SHA-256 are required. Filename IDs and accessions elsewhere remain candidates; verify against the museum image and recorded rights.', 'Title keywords only prioritise review; they do not establish inscription presence.', 'Checksums and image verification apply to the selected batch, not the entire image collection.', 'Catalogue location is not necessarily findspot. No training partitions or historical assertions approved.', 'If few matches, inspect image_inventory.csv and manifest_scan.csv; add an explicit local manifest instead of fuzzy matching.']}
    c.write_json(output / 'summary.json', summary)
    write_viewer(output, queue, summary)
    return summary


def import_review(root, batch, review, output):
    root, batch = Path(root).resolve(strict=True), Path(batch).resolve(strict=True)
    summary = json.loads((batch / 'summary.json').read_text(encoding='utf-8'))
    if str(root) != summary['dataset_root'] or c.sha(root / CATALOGUE) != summary['catalogue_sha256'] or c.sha(batch / 'queue.json') != summary['queue_sha256']:
        raise ValueError('Review batch root/catalogue/queue fingerprint mismatch')
    queue = {row['candidate_id']: row for row in json.loads((batch / 'queue.json').read_text(encoding='utf-8'))}
    if not queue:
        raise ValueError('No candidates in this batch; prepare a usable batch before review')
    review = Path(review).resolve(strict=True)
    rows = c.read_csv(review)
    if not rows:
        raise ValueError('No reviewed rows; review actual signs first')
    seen = set()
    for row in rows:
        key = row.get('candidate_id')
        candidate = queue.get(key)
        if candidate is None or key in seen:
            raise ValueError('Unknown or repeated candidate')
        seen.add(key)
        if any(row.get(f) != candidate[f] for f in ('object_id', 'local_image_path', 'image_sha256')):
            raise ValueError('Reviewed association differs from selected candidate')
        if any(row.get(f) != 'YES' for f in ('association_confirmed', 'rights_confirmed', 'regions_confirmed')):
            raise ValueError('Explicit association, rights and region review required')
        if not all(str(row.get(f, '')).strip() for f in ('reviewer', 'inscription_id', 'association_evidence', 'rights_evidence', 'regions_json')):
            raise ValueError('Missing reviewer or evidence')
        source = (root / candidate['local_image_path']).resolve(strict=True)
        if not source.is_relative_to(root):
            raise ValueError('Reviewed image outside dataset root')
        verify_commons_evidence(root, candidate['evidence'], c.sha(source))
        regions = json.loads(row['regions_json'])
        if not isinstance(regions, list) or not regions:
            raise ValueError('No reviewed sign boxes')
        boxes = []
        for region in regions:
            box = region.get('bbox') if isinstance(region, dict) else None
            if not isinstance(box, list) or len(box) != 4 or any(type(x) is not int for x in box) or box in boxes or not (0 <= box[0] < box[2] <= candidate['width'] and 0 <= box[1] < box[3] <= candidate['height']):
                raise ValueError('Invalid or duplicate region')
            boxes.append(box)
    records = r.museum_records(root, review)
    if len(records) != len(rows):
        raise ValueError('Review import count mismatch')
    for record, row in zip(records, rows):
        record['museum_catalogue_evidence']['image_association_candidates'] = queue[row['candidate_id']]['evidence']
        record['revision_sha256'] = o.digest({k: v for k, v in record.items() if k != 'revision_sha256'})
    out = r.fresh(output, root, batch, review.parent)
    r.write_export(out, records, {'museum_review_sha256': c.sha(review), 'review_batch_sha256': c.sha(batch / 'summary.json'), 'review_queue_sha256': summary['queue_sha256'], 'status': 'PROVISIONAL_MUSEUM_REVIEW', 'training_approved': False})
    r.review_template(records, out)
    return {'observations': len(records), 'signs': sum(len(x['occurrences']) for x in records), 'training_approved': False, 'partition': 'unassigned'}


VIEWER = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>PictoGlyph | MET evidence review</title>
<style>body{margin:0;background:#f2f1ed;color:#263d43;font:15px system-ui}header{background:#263d43;color:#fff;padding:20px}main{max-width:1300px;margin:auto;padding:18px}section{background:white;padding:18px;border-radius:8px;margin-bottom:14px}.layout{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:15px}@media(max-width:850px){.layout{display:block}}canvas{max-width:100%;height:auto;touch-action:none;cursor:crosshair}button,input,textarea,select{font:inherit}button{background:#346b74;color:white;border:0;padding:9px 13px;border-radius:5px;margin:4px;cursor:pointer}button:disabled{opacity:.4;cursor:default}label{display:block;margin:9px 0}input:not([type=checkbox]),textarea,select{width:100%;box-sizing:border-box;padding:6px;border:1px solid #adb5b3;border-radius:4px}textarea{min-height:68px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}small{display:block;color:#566568}#status{font-weight:600}a{color:#346b74}header small{color:#dae4e4}.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:4px}#regions li{padding:4px}#regions button{padding:3px 7px}</style></head>
<body><header><h1>PictoGlyph · MET evidence review</h1><small>Candidate associations only · no automatic training approval</small></header>
<main><section><p id="overview"></p><p>Verify the object against the museum record and local full-resolution image. A catalogue public-domain flag alone is not a rights review. Draw a box around each individual sign; leave the Gardiner code blank if unknown. Record an inscription identifier only when the depicted signs belong to that inscription. Preview boxes are converted back into original image pixels.</p><p>Save reviewed rows before leaving this page. Changes remain in this page's memory until you export. Skipped images are not imported.</p><div class="toolbar"><button id="prev">Previous</button><button id="next">Next</button><button id="download">Export reviewed CSV</button><span id="progress"></span></div><p id="status" role="status"></p></section>
<div id="workspace" class="layout"><section><h2 id="title"></h2><small id="identifier"></small><p><a id="museum" target="_blank" rel="noopener noreferrer">Open museum object record</a></p><canvas id="canvas"></canvas><label>Gardiner code for next box (optional)<input id="code" placeholder="e.g. G17"></label><p>Drag across the image to add one sign box. For small signs, inspect the original file before confirming the boundaries.</p><ol id="regions"></ol><button id="undo">Remove last box</button><button id="clear">Clear boxes</button><details><summary>Original file and association evidence</summary><pre id="evidence"></pre></details></section>
<section><h2>Catalogue metadata</h2><pre id="metadata"></pre><h2>Review this image</h2><label>Reviewer<input id="reviewer"></label><label>Inscription identifier within this object<input id="inscription_id" placeholder="Your recorded inscription identifier"></label><label>Evidence linking this image to this object<textarea id="association_evidence"></textarea></label><label>Image rights evidence (source URL / licence / terms)<textarea id="rights_evidence"></textarea></label><label><input type="checkbox" id="association_confirmed"> I verified the actual image-to-object association.</label><label><input type="checkbox" id="rights_confirmed"> I verified the image rights for this intended use.</label><label><input type="checkbox" id="regions_confirmed"> I checked the sign boxes and recorded only labels I can support.</label><button id="accept">Save reviewed image</button><button id="reject">Skip / not suitable</button><small>Saving is a recorded human assertion, not historical verification or training approval.</small></section></div></main>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
'use strict';
const payload=JSON.parse(document.getElementById('payload').textContent),queue=payload.queue,fields=payload.fields;
const el=id=>document.getElementById(id),canvas=el('canvas'),ctx=canvas.getContext('2d');
const inputs=['reviewer','inscription_id','association_evidence','rights_evidence'],checks=['association_confirmed','rights_confirmed','regions_confirmed'];
const drafts=new Map(),accepted=new Map();let index=0,regions=[],img=null,start=null,drag=null,loadId=0,ready=false,dirty=false;
function message(s){el('status').textContent=s}
function stash(){if(!queue.length)return;drafts.set(queue[index].candidate_id,{regions:structuredClone(regions),values:Object.fromEntries(inputs.map(k=>[k,el(k).value])),checks:Object.fromEntries(checks.map(k=>[k,el(k).checked]))})}
function progress(){el('progress').textContent=`${index+1} / ${queue.length} · ${accepted.size} reviewed`;el('prev').disabled=index===0;el('next').disabled=index===queue.length-1;el('download').disabled=!accepted.size;el('accept').disabled=!ready}
function draw(){if(!img||!ready)return;ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(img,0,0,canvas.width,canvas.height);let row=queue[index];ctx.strokeStyle='#15a6ce';ctx.fillStyle='#15a6ce';ctx.lineWidth=Math.max(2,canvas.width/600);ctx.font=`${Math.max(13,canvas.width/80)}px sans-serif`;regions.forEach((r,i)=>{let b=r.bbox,x=b[0]*canvas.width/row.width,y=b[1]*canvas.height/row.height,w=(b[2]-b[0])*canvas.width/row.width,h=(b[3]-b[1])*canvas.height/row.height;ctx.strokeRect(x,y,w,h);ctx.fillText(`${i+1} ${r.gardiner||'?'}`,x+3,Math.max(15,y-3))});if(start&&drag){ctx.strokeStyle='#f5c050';ctx.strokeRect(start.x,start.y,drag.x-start.x,drag.y-start.y)}}
function renderRegions(){el('regions').replaceChildren();regions.forEach((r,i)=>{let li=document.createElement('li');li.textContent=`${r.gardiner||'Unknown'} · [${r.bbox.join(', ')}] `;let b=document.createElement('button');b.textContent='Remove';b.onclick=()=>{regions.splice(i,1);edited();renderRegions()};li.append(b);el('regions').append(li)});draw()}
function edited(){dirty=true;accepted.delete(queue[index].candidate_id);el('regions_confirmed').checked=false;progress()}
function load(){let row=queue[index],d=drafts.get(row.candidate_id);regions=structuredClone(d?.regions||[]);for(let k of inputs)el(k).value=d?.values[k]||'';for(let k of checks)el(k).checked=d?.checks[k]||false;el('code').value='';el('title').textContent=row.title||'Untitled object';el('identifier').textContent=`MET ${row.object_id} · accession ${row.accession} · ${row.width} × ${row.height}`;el('museum').href=row.object_url;el('metadata').textContent=Object.entries(row.catalogue_metadata).filter(([k,v])=>['Title','Object Date','Object Begin Date','Object End Date','Period','Medium','Culture','Geography Type','Country','Region','City','Excavation','Object Number'].includes(k)&&v!==null&&v!=='').map(([k,v])=>`${k}: ${v}`).join('\n')||'Not recorded';el('evidence').textContent=payload.root+'/'+row.local_image_path+'\nSHA-256: '+row.image_sha256+'\n'+JSON.stringify(row.evidence,null,2);ready=false;start=drag=null;canvas.width=1;canvas.height=1;let token=++loadId;img=new Image();img.onload=()=>{if(token!==loadId)return;canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;ready=true;renderRegions();progress()};img.onerror=()=>{if(token===loadId)message('Preview could not be opened; do not approve this image.')};img.src=row.preview;progress();message(accepted.has(row.candidate_id)?'Reviewed; changes require saving again.':'Candidate only — review required.')}
function point(e){let r=canvas.getBoundingClientRect();return {x:Math.max(0,Math.min(canvas.width,(e.clientX-r.left)*canvas.width/r.width)),y:Math.max(0,Math.min(canvas.height,(e.clientY-r.top)*canvas.height/r.height))}}
canvas.onpointerdown=e=>{if(!ready||e.button!==0)return;start=point(e);drag=start;canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(start){drag=point(e);draw()}};
canvas.onpointercancel=()=>{start=drag=null;draw()};
canvas.onpointerup=e=>{if(!start)return;let end=point(e),row=queue[index],code=el('code').value.trim().toUpperCase();let box=[Math.floor(Math.min(start.x,end.x)*row.width/canvas.width),Math.floor(Math.min(start.y,end.y)*row.height/canvas.height),Math.min(row.width,Math.ceil(Math.max(start.x,end.x)*row.width/canvas.width)),Math.min(row.height,Math.ceil(Math.max(start.y,end.y)*row.height/canvas.height))];let moved=Math.abs(end.x-start.x)>=2&&Math.abs(end.y-start.y)>=2;start=drag=null;if(!moved||box[2]<=box[0]||box[3]<=box[1]){draw();return}if(code&&!/^([A-IK-Z]|AA)\d{1,3}[A-Z]?$/.test(code)){message('Use a complete Gardiner code or leave it blank.');draw();return}if(regions.some(r=>JSON.stringify(r.bbox)===JSON.stringify(box))){message('Duplicate box.');draw();return}regions.push({bbox:box,gardiner:code||null});edited();renderRegions();message('Box added. Verify against the original image before saving.')};
for(let k of inputs.concat(checks))el(k).oninput=()=>{accepted.delete(queue[index].candidate_id);dirty=true;progress()};
el('undo').onclick=()=>{if(regions.length){regions.pop();edited();renderRegions()}};el('clear').onclick=()=>{regions=[];edited();renderRegions()};
function move(n){stash();index=Math.max(0,Math.min(queue.length-1,index+n));load()};el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);
el('accept').onclick=()=>{if(!ready||!regions.length||inputs.some(k=>!el(k).value.trim())||checks.some(k=>!el(k).checked)){message('Complete all evidence fields, at least one box, and all three review confirmations.');return}let row=queue[index],record=Object.fromEntries(fields.map(k=>[k,row[k]||'']));for(let k of inputs)record[k]=el(k).value.trim();for(let k of checks)record[k]='YES';record.regions_json=JSON.stringify(regions);accepted.set(row.candidate_id,record);stash();dirty=true;progress();message('Reviewed row saved in this page. Export CSV before closing.')};
el('reject').onclick=()=>{accepted.delete(queue[index].candidate_id);dirty=true;move(1);message('Previous image excluded from export.')};
function quote(s){return '"'+String(s??'').replaceAll('"','""')+'"'}
el('download').onclick=()=>{if(!accepted.size)return;let csv=[fields.map(quote).join(','),...Array.from(accepted.values(),r=>fields.map(k=>quote(r[k])).join(','))].join('\r\n')+'\r\n';let url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));let a=document.createElement('a');a.href=url;a.download='museum_review.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);dirty=false;message('CSV export requested. Verify the saved file before importing.')};
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=''}});
el('overview').textContent=`${payload.total} local images · ${payload.objects} candidate objects · ${queue.length} images in this review batch`;
if(queue.length)load();else{el('workspace').hidden=true;for(let k of ['prev','next','download'])el(k).disabled=true;message('No usable candidates in this batch. Inspect image_inventory.csv and manifest_scan.csv; explicit source mappings may be required.')}
</script></body></html>'''


def write_viewer(output, queue, summary):
    payload = json.dumps({'queue': queue, 'fields': REVIEW_FIELDS, 'root': summary['dataset_root'], 'total': summary['local_images'], 'objects': summary['candidate_objects']}, ensure_ascii=True, allow_nan=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    (output / 'index.html').write_text(VIEWER.replace('__PAYLOAD__', payload), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    scan = sub.add_parser('prepare')
    ingest = sub.add_parser('import-reviewed')
    for p in (scan, ingest):
        p.add_argument('--root', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
    scan.add_argument('--images', type=Path)
    scan.add_argument('--manifest', type=Path, action='append', default=[])
    scan.add_argument('--limit', type=int, default=24)
    scan.add_argument('--offset', type=int, default=0)
    scan.add_argument('--max-manifest-mb', type=int, default=32)
    ingest.add_argument('--batch', type=Path, required=True)
    ingest.add_argument('--review', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        result = prepare(args.root, args.images or args.root / 'met-pilot/images', args.output, args.limit, args.offset, args.manifest, args.max_manifest_mb)
        print(json.dumps(result, indent=2), flush=True)
        print('Open', args.output / 'index.html', flush=True)
    else:
        print(json.dumps(import_review(args.root, args.batch, args.review, args.output), indent=2), flush=True)


if __name__ == '__main__':
    main()
