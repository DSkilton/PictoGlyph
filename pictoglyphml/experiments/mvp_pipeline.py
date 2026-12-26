"""Read-only inventory, permission-gated import preparation, and paired observation evaluation."""
from __future__ import annotations

from pictoglyphml.embeddings.validation import valid_unit_vectors

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path, PurePosixPath

import numpy as np

from pictoglyphml.configuration import ingestion as IC

from . import multiscript_explorer as ex

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp', '.bmp', '.gif', '.jp2'}
RESERVED = {'test', 'tests', 'testing', 'val', 'valid', 'validation', 'dev', 'eval', 'evaluation', 'holdout', 'heldout', 'benchmark'}
CONTEXT = ('style', 'material', 'region', 'period', 'site')
MISSING = {'', '-', '?', 'unknown', 'none', 'null', 'n/a', 'not recorded', 'uncertain'}
PROFILE_KEY = 'siglip2-rgb-8ef1cec8b68988191a1a3fa12dc054fd87bff3fcd8683ffab57091d875083cd8'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=True, allow_nan=False)


def fresh(output, *inputs):
    p = Path(output).resolve()
    if any(p == Path(x).resolve() or p.is_relative_to(Path(x).resolve()) for x in inputs):
        raise ValueError('Output must be outside input directories')
    p.mkdir(parents=True, exist_ok=False)
    return p


def reserved(name):
    return bool(set(re.split(r'[^a-z0-9]+', str(name).casefold())) & RESERVED)


def image_name(name):
    return PurePosixPath(str(name)).suffix.casefold() in IMAGE_SUFFIXES


def file_kind(name):
    lower = str(name).casefold()
    if image_name(lower): return 'image'
    if lower.endswith('.zip'): return 'zip'
    if lower.endswith(('.tar','.tar.gz','.tgz','.tar.bz2','.tbz2','.tar.xz','.txz')): return 'tar'
    if lower.endswith('.parquet'): return 'parquet'
    if lower.endswith(('.7z','.rar','.gz','.h5','.hdf5','.mat','.npz','.arrow','.pdf','.svg','.csv')): return 'other_format'
    return 'other'


def collection(path):
    return '/'.join(PurePosixPath(path).parts[:2])


def known_hashes(experiments, cache=None, exclude=None):
    known = defaultdict(set)
    profiles = {}
    for run in sorted(Path(experiments).iterdir()):
        if exclude is not None and run.resolve()==Path(exclude).resolve(): continue
        if not run.is_dir() or not (run/'summary.json').is_file() or not (run/'observations.jsonl').is_file() or not (run/'embeddings.npz').is_file(): continue
        summary = read(run/'summary.json')
        if summary.get('status') not in ex.STATUSES: continue
        if summary.get('training_approved') is not False: raise ValueError(f'Unexpected approval state: {run}')
        profile = summary['protocol']['profile']
        if profile.get('model') != ex.MODEL or profile.get('revision') != ex.REVISION or any(not profile.get(k) for k in ex.PROFILE_FIELDS): raise ValueError(f'Invalid encoder profile: {run}')
        key = hashlib.sha256(json.dumps({k:profile[k] for k in ex.PROFILE_FIELDS},sort_keys=True).encode()).hexdigest()
        rows = [json.loads(l) for l in (run/'observations.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
        with np.load(run/'embeddings.npz', allow_pickle=False) as data:
            ids = data['record_ids'].tolist(); vectors = data['vectors']
            if len(ids)!=len(rows) or len(ids)!=summary['records'] or len(set(ids))!=len(ids) or {r['record_id'] for r in rows}!=set(ids) or not valid_unit_vectors(vectors, len(ids), IC.SIGLIP_EMBEDDING_DIMENSION): raise ValueError(f'Invalid saved vector export: {run}')
        for row in rows:
            if not ex.is_sha(row['image_sha256']): raise ValueError('Invalid image checksum')
            known[row['image_sha256']].add('exploratory:'+key)
        profiles[key] = {k:profile[k] for k in ex.PROFILE_FIELDS}
    cache_count = 0
    if cache:
        cache = Path(cache); profile=read(cache/'embedding_profile.json'); key=profile.pop('profile_sha256')
        if key!=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest() or ex.digest(cache/'split.csv')!=profile['split_sha256']: raise ValueError('MMM cache provenance mismatch')
        with closing(sqlite3.connect((cache/'embeddings.sqlite3').resolve(strict=True).as_uri()+'?mode=ro',uri=True)) as db:
            for sha, in db.execute("SELECT DISTINCT checksum FROM vectors WHERE profile=? AND variant='rgb' AND dimension=768 AND length(vector)=3072",(key,)):
                if not ex.is_sha(sha): raise ValueError('Invalid MMM checksum')
                known[sha].add('mmm-index:'+key);cache_count+=1
    return known,profiles,cache_count


def audit(root, experiments, output, cache=None, hash_images=False):
    root=Path(root).resolve(strict=True); output=fresh(output,root); known,profiles,cache_count=known_hashes(experiments,cache)
    totals=Counter(); groups=defaultdict(Counter); issues=[]; unique=set(); embedded=set(); progress=0
    with (output/'inventory.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['collection','path','member','kind','bytes','status','sha256','indexed_profiles'])
        def emit(rel,member,kind,size,status,sha=''):
            group=collection(rel); totals[status]+=1;groups[group][status]+=1
            matches=sorted(known.get(sha,()))
            if sha:
                unique.add(sha)
                if matches: embedded.add(sha);totals['matched_image_occurrences']+=1;groups[group]['matched_image_occurrences']+=1
            writer.writerow([group,rel,member,kind,size,status,sha,';'.join(matches)])
        def image(rel,member,size,stream=None):
            if reserved(rel) or reserved(member): return emit(rel,member,'image',size,'reserved_image')
            if not hash_images: return emit(rel,member,'image',size,'image_not_hashed')
            if size>ex.MAX_BYTES or size<1: return emit(rel,member,'image',size,'image_size_excluded')
            try:
                if stream is None:
                    sha=ex.digest(root/rel)
                else:
                    data=stream.read(ex.MAX_BYTES+1)
                    if len(data)!=size: raise ValueError('Image byte length mismatch')
                    sha=hashlib.sha256(data).hexdigest()
                emit(rel,member,'image',size,'hashed_image',sha)
            except (OSError,ValueError,RuntimeError,zipfile.BadZipFile) as e:
                emit(rel,member,'image',size,'image_read_error');issues.append({'path':rel,'member':member,'reason':str(e)})
        def walk_error(e): issues.append({'path':str(e.filename),'reason':str(e)});totals['directory_read_error']+=1
        for directory, dirs, files in os.walk(root,followlinks=False,onerror=walk_error):
            dirs[:]=sorted(d for d in dirs if not (Path(directory)/d).is_symlink())
            for name in sorted(files):
                p=Path(directory)/name; rel=p.relative_to(root).as_posix()
                if p.is_symlink(): emit(rel,'','link',0,'symlink_excluded');continue
                try:
                    stat=p.stat();k=file_kind(name);progress+=1
                    if k=='image': image(rel,'',stat.st_size)
                    elif k=='zip':
                        emit(rel,'',k,stat.st_size,'container_indexed')
                        with zipfile.ZipFile(p) as z:
                            for member in z.infolist():
                                if member.is_dir(): continue
                                if image_name(member.filename):
                                    if hash_images and not reserved(rel) and not reserved(member.filename) and 0<member.file_size<=ex.MAX_BYTES:
                                        with z.open(member) as stream: image(rel,member.filename,member.file_size,stream)
                                    else: image(rel,member.filename,member.file_size)
                                elif file_kind(member.filename) in {'zip','tar','parquet','other_format'}: emit(rel,member.filename,'nested','', 'nested_or_unsupported_pending')
                    elif k=='tar':
                        emit(rel,'',k,stat.st_size,'container_indexed')
                        with tarfile.open(p,'r|*') as t:
                            for member in t:
                                if not member.isfile(): continue
                                if image_name(member.name):
                                    if hash_images and not reserved(rel) and not reserved(member.name) and 0<member.size<=ex.MAX_BYTES:
                                        with t.extractfile(member) as stream: image(rel,member.name,member.size,stream)
                                    else: image(rel,member.name,member.size)
                                elif file_kind(member.name) in {'zip','tar','parquet','other_format'}: emit(rel,member.name,'nested','','nested_or_unsupported_pending')
                    elif k=='parquet':
                        try:
                            import pyarrow.parquet as pq
                            pf=pq.ParquetFile(p); names=pf.schema_arrow.names
                            candidates=[n for n in ('image','im','img','pixel_values','image_bytes') if n in names]
                            emit(rel,'',k,stat.st_size,'parquet_image_rows_pending' if len(candidates)==1 else 'parquet_metadata_or_unknown')
                            if len(candidates)==1: totals['parquet_candidate_rows']+=pf.metadata.num_rows;groups[collection(rel)]['parquet_candidate_rows']+=pf.metadata.num_rows
                        except (ImportError,ValueError,OSError) as e: emit(rel,'',k,stat.st_size,'parquet_uninspected');issues.append({'path':rel,'reason':str(e)})
                    else: emit(rel,'',k,stat.st_size,'unsupported_or_metadata' if k=='other_format' else 'non_image_file')
                    if progress%1000==0: f.flush();print(f'{progress:,} filesystem files indexed',flush=True)
                except (OSError,ValueError,RuntimeError,tarfile.TarError,zipfile.BadZipFile,NotImplementedError) as e:
                    emit(rel,'','unknown',0,'file_or_container_error');issues.append({'path':rel,'reason':str(e)})
    result={'status':'LIBRARY_COVERAGE_AUDIT','root':str(root),'hash_images':hash_images,'filesystem_files_examined':progress,'counts':dict(totals),'collections':{k:dict(v) for k,v in groups.items()},'unique_hashed_images':len(unique),'unique_hashed_images_with_indexed_vector':len(embedded),'hashed_subset_coverage':len(embedded)/len(unique) if unique else None,'known_unique_export_or_cache_hashes':len(known),'mmm_indexed_hashes':cache_count,'exploratory_profiles':profiles,'issues':len(issues),'notes':['Inventory is not an eligibility grant. Exact-byte matches to indexed vectors are not proof that every vector was independently verified; MMM counts are index-only. MET prompt scores are not embeddings. Nested archives, parquet image rows and unsupported formats remain pending; no full-library percentage is claimed. No source files or database rows changed.']}
    write(output/'summary.json',result);write(output/'issues.json',issues);print(json.dumps(result,indent=2));return result


def joined(manifest_path,reviews_path):
    manifest=read(manifest_path); review=read(reviews_path)
    if review['manifestSha256']!=ex.digest(manifest_path) or manifest['status']!='REVIEW_QUEUE_NOT_TRAINING': raise ValueError('Review manifest mismatch')
    rows={r['record_id']:r for r in manifest['records']};items=review['reviews'];ids=[r['recordId'] for r in items]
    if len(rows)!=len(manifest['records']) or len(set(ids))!=len(ids) or not set(ids)<=rows.keys(): raise ValueError('Duplicate or missing IDs')
    result=[]
    for item in items:
        row=rows[item['recordId']];g=item['geometry'];x,y,w,h=[g[k] for k in ('x','y','width','height')]
        if any(type(v) is not int for v in (x,y,w,h)) or min(x,y)<0 or min(w,h)<1 or x+w>row['width'] or y+h>row['height']: raise ValueError('Invalid geometry')
        result.append((row,item))
    return review,result


def source_fingerprint(row): return row.get('container_sha256') or row['image_sha256']


def registry_template(manifest_path,reviews_path,output):
    review, pairs=joined(manifest_path,reviews_path); groups={}
    for row,item in pairs:
        if item['decision']!='SINGLE_SIGN': continue
        key=(row['collection'],row['path'],source_fingerprint(row))
        entry=groups.setdefault(key,{'collection':key[0],'path':key[1],'sha256':key[2],'decision':'PENDING','licence':'','source_url':'','attribution':'','published_md5':'','published_sha256':'','approved_by':'','notes':'','candidate_count':0})
        entry['candidate_count']+=1
        if row['collection']=='devanagari-uci':
            entry.update(licence='CC BY 4.0',source_url='https://doi.org/10.24432/C5XS53',attribution='Acharya and Gyawali (2015), Devanagari Handwritten Character Dataset, UCI Machine Learning Repository',published_sha256='752e6a2e6b0d1b475375e6a9db937918bbbf7c6b7d137dbe234264029fd3b88d',notes='Previously imported pilot; confirm scope for additional images.')
        elif row['collection']=='dzongkha-digits':
            entry.update(licence='CC BY 4.0',source_url='https://doi.org/10.5281/zenodo.6271560',attribution='Tawmo, Adhikary, Dadure and Pakray (2022), Dzongkha Handwritten Digit Dataset, Zenodo',published_md5='6f6d82413a6de6bbdefa99c33502b3df')
        elif row['collection']=='maya-twkm-huggingface':
            entry.update(source_url='https://huggingface.co/datasets/tadad/twkm-maya-glyphs',notes='CC BY 4.0 standardised drawings only; check per-row drawing_license, drawing_creator and image SHA before approval. Do not approve entire mixed shard.')
        elif row['collection']=='classical-hiragana': entry.update(licence='CC BY-SA 4.0',source_url='https://doi.org/10.5281/zenodo.18765466',attribution='Jibo-labeled classical hiragana image dataset; underlying Nihon kotenseki kuzushiji dataset',notes='Verify original archive and attribution; share-alike obligations apply when applicable.')
        elif row['collection']=='mmm-egyptian-reference': entry.update(licence='CC BY-SA 4.0',source_url='https://github.com/imak-ai-lab/egyptian-hieroglyph-datasets',attribution='iMak AI Lab, MMM dataset; annotations derived from TLA and AAEW',notes='Check dataset release and underlying image rights before approval; reference-only source images.')
        elif row['collection']=='hhd-hebrew-v2': entry.update(source_url='https://doi.org/10.5281/zenodo.6855441',published_md5='6ac8a27c73ece29e94269675305734e6',notes='Exact version and rights to be verified.')
        elif row['collection']=='brahmigan': entry.update(decision='EXCLUDE_SYNTHETIC',notes='Generated filenames gen_; keep separate from historical evidence.')
    write(output,{'manifestSha256':review['manifestSha256'],'entries':list(groups.values()),'notes':['Approval applies only to the exact source fingerprint and explicitly permitted local inference/import scope. Set decision APPROVED_LOCAL and approved_by only after verifying image rights and attribution. No training approval. Do not approve mixed-rights shards without row-level evidence.']})
    print(f'{len(groups)} exact-source permission entries written to {output}')


def verified_entry(entry,root):
    if entry['decision']!='APPROVED_LOCAL': return False
    if any(not isinstance(entry.get(k),str) or len(entry[k].strip())<2 for k in ('licence','source_url','attribution','approved_by')) or not entry['source_url'].startswith('https://'): raise ValueError('Incomplete approved rights evidence')
    if entry['collection'] in {'brahmigan','maya-twkm-huggingface'}: raise ValueError('Synthetic or mixed-rights source needs separate handling')
    path=ex.checked_path(root,entry['path'])
    if ex.digest(path)!=entry['sha256']: raise ValueError('Approved source bytes changed')
    if entry.get('published_sha256') and entry['published_sha256']!=entry['sha256']: raise ValueError('Published SHA-256 differs')
    if entry.get('published_md5'):
        with path.open('rb') as f: actual=hashlib.file_digest(f,'md5').hexdigest()
        if actual!=entry['published_md5']: raise ValueError('Published MD5 differs')
    return True


def prepare_import(pack,reviews_path,registry_path,root,output):
    pack=Path(pack);review,pairs=joined(pack/'manifest.json',reviews_path);registry=read(registry_path)
    if registry['manifestSha256']!=review['manifestSha256']: raise ValueError('Registry mismatch')
    approved={}
    for entry in registry['entries']:
        key=(entry['collection'],entry['path'],entry['sha256'])
        if key in approved: raise ValueError('Duplicate approved entry')
        if verified_entry(entry,root): approved[key]=entry
    selected=[];pending=Counter(); metadata_counts=Counter()
    for row,item in pairs:
        if item['decision']!='SINGLE_SIGN': continue
        key=(row['collection'],row['path'],source_fingerprint(row));entry=approved.get(key)
        meta=row.get('source_row_metadata',{});metadata_counts.update(k for k,v in meta.items() if str(v).strip().casefold() not in MISSING)
        if not entry: pending['rights_or_synthetic']+=1;continue
        if reserved(row['path']) or row.get('source_partition')=='reserved': pending['reserved']+=1;continue
        evidence=item.get('evidence','').casefold()
        if any(x in evidence for x in ('multiple signs','uncertain','unsuitable')): pending['decision_evidence_conflict']+=1;continue
        rights=f"{entry['licence']}; {entry['attribution']}; {entry['source_url']}; SHA-256 {entry['sha256']}; local research permission checked by {entry['approved_by']}; no training approval."
        selected.append({**item,'localResearchAllowed':True,'rightsEvidence':rights})
    write(output,{'manifestSha256':review['manifestSha256'],'reviews':selected});print(json.dumps({'eligible':len(selected),'pending':dict(pending),'source_metadata_fields':dict(metadata_counts)},indent=2));return selected


def metadata_audit(manifest_path,reviews_path,output):
    _,pairs=joined(manifest_path,reviews_path);output=fresh(output);counts=defaultdict(Counter); decisions=defaultdict(Counter); labels=defaultdict(Counter); records=[]
    for row,item in pairs:
        name=row['collection'];decisions[name][item['decision']]+=1
        if item['decision']!='SINGLE_SIGN':continue
        meta=row.get('source_row_metadata',{});fields={k:v for k,v in meta.items() if k!='archive_member_offset' and isinstance(v,(str,int,float)) and str(v).strip().casefold() not in MISSING}
        member=str(row.get('archive_member_or_row') or row['path']);parts=PurePosixPath(member).parts
        hints={}
        if name=='devanagari-uci' and len(parts)>=2 and re.fullmatch(r'(?:character|digit)_\d+_.+|digit_\d+',parts[-2]):hints['source_class_hint']=parts[-2]
        elif name in {'dzongkha-digits','hhd-hebrew-v2','bangla-small'} and len(parts)>=2 and parts[-2].isdigit():hints['source_class_hint']=parts[-2]
        elif name=='classical-hiragana' and len(parts)>=2 and re.fullmatch(r'U\+[0-9A-Fa-f]{4,6}',parts[-2]):hints['unicode_variant_hint']=parts[-2]
        elif name=='cyrillic-uppercase' and len(parts)>=2:hints['source_class_hint']=parts[-2]
        elif name=='hieratic-papyrus-dataverse' and len(parts)>=4:
            hints.update(source_document_path_hint=parts[-2],region_path_hint=parts[-3],facsimile_maker_path_hint=parts[-4])
        if fields.get('gardiner_label'):labels[name][fields['gardiner_label']]+=1
        elif hints.get('source_class_hint'):labels[name][hints['source_class_hint']]+=1
        counts[name]['single_signs']+=1
        for field in ('style','material','region','period','site','chronology','source_document','document_component','gardiner_label','trade_routes','religion','culture','recording_institution'):
            if field in fields:counts[name][field]+=1
        records.append({'record_id':row['record_id'],'source_sha256':row['image_sha256'],'collection':name,'source_path':row['path'],'member':member,'source_recorded':fields,'unverified_path_hints':hints,'script_hint':row.get('source_script_hint'),'synthetic_candidate':name=='brahmigan' and PurePosixPath(member).name.startswith('gen_'),'training_approved':False})
    write(output/'metadata_records.json',records);report={'status':'SOURCE_METADATA_AUDIT','manifest_sha256':ex.digest(manifest_path),'decisions':{k:dict(v) for k,v in decisions.items()},'coverage':{k:dict(v) for k,v in counts.items()},'source_class_frequencies':{k:dict(v) for k,v in labels.items()},'notes':['Missing fields are unknown, not negative historical evidence. Path hints are unverified and are not automatically written as verified identities. Class frequencies use catalogue labels or path hints, not independent sign validation.']};write(output/'summary.json',report);print(json.dumps(report,indent=2));return report


def approve_known(registry_path,root,collection_name,reviewer,output):
    registry=read(registry_path);matched=0
    if not reviewer.strip():raise ValueError('Operator name required')
    for e in registry['entries']:
        if e['collection']!=collection_name:continue
        if not (e.get('published_sha256') or e.get('published_md5')) or not e.get('licence'):raise ValueError('No confirmed published checksum and licence for this entry')
        e.update(decision='APPROVED_LOCAL',approved_by=reviewer)
        verified_entry(e,root);matched+=1
    if not matched:raise ValueError('Collection not found')
    write(output,registry);print(f'{matched} exact source entries approved for local use only')


def snapshot(profile,output):
    from .observation_review_import import api
    records=api('/research/observations/analysis?profileKey='+profile+'&limit=5000')
    if len(records)>=5000: raise ValueError('Analysis limit reached; export in smaller explicit cohorts')
    # Current endpoint omits source checksum. Obtain it from each current observation.
    for row in records:
        current=api('/research/observations/'+str(row['id']))
        if current['revision']!=row['revision'] or current['cropSha256']!=row['crop_sha256']: raise ValueError('Observation changed during snapshot')
        row['source_sha256']=current['sourceSha256']
    write(output,{'profile_key':profile,'records':records});return records


def assertion(row,field):
    values={str(a['value']).strip() for a in row['metadata_assertions'] if a.get('field')==field and a.get('status') in {'SOURCE_RECORDED','VERIFIED'} and a.get('scope') in {'OBSERVATION','SOURCE_RECORD','EXPLORATORY_SOURCE_HINT'} and isinstance(a.get('value'),(str,int,float)) and str(a['value']).strip().casefold() not in MISSING}
    return next(iter(values)) if len(values)==1 else None


def retrieval_baseline(rows,representations):
    labels=[assertion(r,'gardiner_label') for r in rows];groups=[assertion(r,'document_component') or assertion(r,'source_document') for r in rows]
    # Restrict to a single labelled catalogue; do not compare unrelated label namespaces.
    eligible=[i for i,r in enumerate(rows) if r['source_id']=='exploratory-mmm-egyptian-reference' and labels[i] and groups[i]]
    queries=[]; unsupported=0
    for i in eligible:
        refs=[j for j in eligible if groups[j]!=groups[i] and rows[j]['crop_sha256']!=rows[i]['crop_sha256']]
        if not any(labels[j]==labels[i] for j in refs): unsupported+=1;continue
        queries.append((i,refs))
    if not queries: return {'status':'BLOCKED_NO_GROUP_DISJOINT_LABELLED_POSITIVES','labelled_grouped':len(eligible),'unsupported_queries':unsupported}
    result={}
    for name,x in representations.items():
        ranks=[]
        for i,refs in queries:
            ranked=sorted(refs,key=lambda j:(-float(x[i]@x[j]),str(rows[j]['id'])))
            ranks.append(next(k+1 for k,j in enumerate(ranked) if labels[j]==labels[i]))
        a=np.asarray(ranks);result[name]={'top1':float(np.mean(a<=1)),'top5':float(np.mean(a<=5)),'top10':float(np.mean(a<=10)),'mrr':float(np.mean(1/a))}
    return {'status':'EXPLORATORY_GROUP_DISJOINT_RETRIEVAL','queries':len(queries),'unsupported_queries':unsupported,'labelled_grouped':len(eligible),'metrics':result,'notes':'Source-recorded catalogue identities; leave-document-out, no training, no claim of independent specialist validation. Document IDs are excluded from features.'}


def compare(snapshot_path,runs,output,seed=IC.EXPLORATORY_SEED,skip_umap=False):
    from . import observation_comparison as comparison
    data=read(snapshot_path); records=data['records']; originals,x0,profile,sources,_=ex.load_runs(runs)
    if data['profile_key']!=PROFILE_KEY or profile['encoder_sha256']!='361eb4319140d92632260110e6bbbb7790a31e6239dcdfce6cc5261782675cf5' or any(profile.get(k)!=v for k,v in {'device':'cuda','hardware':'NVIDIA GeForce RTX 5070','dtype':'torch.float16','torch':'2.11.0+cu128','transformers':'5.15.1','numpy':'2.4.6','pillow':'12.3.0'}.items()): raise ValueError('Source and crop encoder compatibility not established; compare the exact pinned profiles')
    index={r['image_sha256']:i for i,r in enumerate(originals)};pairs=[r for r in records if r.get('source_sha256') in index]
    # Keep one crop per source for a paired original-image comparison.
    if len({r['source_sha256'] for r in pairs})!=len(pairs): raise ValueError('Multiple crop observations per source: define a paired cohort explicitly')
    output=fresh(output);report={'status':'PAIRED_COMPARISON','matched':len(pairs),'unmatched':len(records)-len(pairs),'snapshot_sha256':ex.digest(snapshot_path),'inputs':sources}
    if len(pairs)<4 or not any(comparison.metadata(r) for r in pairs):
        report.update(status='BLOCKED_INSUFFICIENT_PAIRED_CONTEXT',metadata_coverage=dict(Counter(k for r in pairs for k in comparison.metadata(r))))
        write(output/'summary.json',report);print(json.dumps(report,indent=2));return report
    rows,x,fused,vocab,dups=comparison.representations(pairs,.25); original=np.stack([x0[index[r['source_sha256']]] for r in rows]); reps={'original':original,'visual_crop':x,'visual_context':fused}; neighbors={}
    for name,v in reps.items():
        dest=output/name;dest.mkdir();neighbors[name]=ex.neighbour_lists(v,rows);ex.render(dest,rows,ex.projections(v,seed,skip_umap),neighbors[name]);page=dest/'index.html';page.write_text(page.read_text(encoding='utf-8').replace('Multiscript visual evidence',name.replace('_',' ').title()).replace('Exploratory raw 768-dimensional image embeddings. Collection labels are source hints, not verified script identities.', 'Paired reviewed observations. Representation: '+name.replace('_',' ')+'.').replace('original 768-dimensional space','selected high-dimensional space').replace('Nearest visual matches','Nearest matches'),encoding='utf-8')
    def overlap(a,b):
        values=[]
        for left,right in zip(neighbors[a],neighbors[b]):
            l={i for i,_ in left['all']};r={i for i,_ in right['all']};values.append(len(l&r)/len(l|r))
        return float(np.mean(values))
    report.update(records=len(rows),duplicate_crops_excluded=dups,metadata_coverage=dict(Counter(k for r in rows for k in r['context_features'])),metadata_weight=.25,original_crop_top10_jaccard=overlap('original','visual_crop'),crop_context_top10_jaccard=overlap('visual_crop','visual_context'),baseline=retrieval_baseline(rows,reps),seed=seed,notes='Fixed descriptive context concatenation, not learned. Independently fitted projection axes not comparable; use high-dimensional neighbours. No training. Source image pairing uses exact source SHA.')
    np.savez_compressed(output/'vectors.npz',observation_ids=np.asarray([r['id'] for r in rows]),**reps);write(output/'summary.json',report);print(json.dumps(report,indent=2));return report


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    def add(name,fields):
        parser=sub.add_parser(name)
        for field in fields: parser.add_argument('--'+field,type=Path,required=True)
        return parser
    a=add('audit',('root','experiments','output'));a.add_argument('--cache',type=Path);a.add_argument('--hash-images',action='store_true')
    add('registry',('manifest','reviews','output'));add('prepare-import',('pack','reviews','registry','root','output'));add('metadata',('manifest','reviews','output'))
    k=add('approve-known',('registry','root','output'));k.add_argument('--collection',required=True);k.add_argument('--reviewer',required=True)
    s=add('snapshot',('output',));s.add_argument('--profile-key',default=PROFILE_KEY)
    c=add('compare',('snapshot','output'));c.add_argument('--run',type=Path,action='append',required=True);c.add_argument('--skip-umap',action='store_true')
    a=p.parse_args()
    if a.action=='audit': audit(a.root,a.experiments,a.output,a.cache,a.hash_images)
    elif a.action=='registry': registry_template(a.manifest,a.reviews,a.output)
    elif a.action=='prepare-import': prepare_import(a.pack,a.reviews,a.registry,a.root,a.output)
    elif a.action=='metadata': metadata_audit(a.manifest,a.reviews,a.output)
    elif a.action=='approve-known': approve_known(a.registry,a.root,a.collection,a.reviewer,a.output)
    elif a.action=='snapshot': snapshot(a.profile_key,a.output)
    else: compare(a.snapshot,a.run,a.output,skip_umap=a.skip_umap)


if __name__=='__main__': main()
