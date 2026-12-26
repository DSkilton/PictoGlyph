"""Resumable, permission-gated frozen inference on explicitly approved source files."""
from __future__ import annotations

from pictoglyphml.embeddings.validation import valid_unit_vectors

from pictoglyphml.embeddings.profile import frozen_profile, shared_source_fingerprints

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from pictoglyphml.configuration import ingestion as IC

from pictoglyphml.experiments import mvp_pipeline as pipeline
from pictoglyphml.experiments import multiscript_explorer as ex


def run(root, experiments, cache, registry, output, encoder, profile, limit=IC.DEFAULT_QUEUE_LIMIT, batch_size=IC.DEFAULT_INGESTION_BATCH_SIZE, exclude_batches=()):
    from pictoglyphml.experiments import multiscript_archives as archives
    root=Path(root).resolve(strict=True);output=Path(output).resolve()
    if output.is_relative_to(root) or root.is_relative_to(output) or not 1<=limit<=IC.MAX_QUEUE_LIMIT or not 1<=batch_size<=IC.MAX_INGESTION_BATCH_SIZE: raise ValueError('Unsafe paths or limits')
    permissions=pipeline.read(registry);approved=[e for e in permissions['entries'] if pipeline.verified_entry(e,root)]
    if not approved: raise ValueError('No exact sources approved for local inference')
    if len({e['path'] for e in approved})!=len(approved): raise ValueError('Duplicate approved source path')
    forbidden,fingerprints=archives.base.excluded_hashes(Path(cache),exclude_batches)
    known,profiles,_=pipeline.known_hashes(experiments,cache,exclude=output)
    key=hashlib.sha256(json.dumps({k:profile[k] for k in ex.PROFILE_FIELDS},sort_keys=True).encode()).hexdigest()
    existing={sha for sha,keys in known.items() if 'exploratory:'+key in keys or any(k.startswith('mmm-index:') for k in keys)}
    protocol={'root':str(root),'profile':profile,'registry_sha256':ex.digest(registry),'fingerprints':fingerprints,'implementation_sha256':ex.digest(__file__),'shared_source_sha256':shared_source_fingerprints()}
    output.mkdir(parents=True,exist_ok=True);dbpath=output/'queue.sqlite3'
    if not dbpath.exists() and any(output.iterdir()): raise ValueError('Choose a fresh queue output')
    added=0;counts=Counter()
    with closing(sqlite3.connect(dbpath)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, value TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS records (sha TEXT PRIMARY KEY, metadata TEXT NOT NULL, vector BLOB NOT NULL)')
        old=db.execute('SELECT value FROM config WHERE id=1').fetchone();encoded=json.dumps(protocol,sort_keys=True)
        if old and old[0]!=encoded: raise ValueError('Resume configuration changed; new output needed')
        if not old: db.execute('INSERT INTO config VALUES (1,?)',(encoded,));db.commit()
        seen={r[0] for r in db.execute('SELECT sha FROM records')};pending=[];staged=set()
        def flush():
            nonlocal added
            if not pending:return
            vectors=np.asarray(encoder([im for row,im in pending]),dtype=np.float32)
            if not valid_unit_vectors(vectors, len(pending), IC.SIGLIP_EMBEDDING_DIMENSION):raise ValueError('Invalid encoder output')
            for (row,_),v in zip(pending,vectors): db.execute('INSERT INTO records VALUES (?,?,?)',(row['image_sha256'],json.dumps(row),v.astype('<f4').tobytes()))
            db.commit();added+=len(pending);seen.update(staged);staged.clear();pending.clear();print(f'{added:,} new embeddings this invocation',flush=True)
        for entry in approved:
            if added>=limit: break
            path=ex.checked_path(root,entry['path']);kind=archives.kind(path.name)
            if kind not in ('image','zip','tar','parquet') or pipeline.reserved(entry['path']): counts['unsupported_or_reserved_source']+=1;continue
            stat=path.stat();row={'collection':entry['collection'],'path':entry['path'],'relative':path.name,'kind':kind,'size':stat.st_size,'mtime_ns':stat.st_mtime_ns,'group':entry['collection'],'source_script_hint':archives.SCRIPT_HINTS.get(entry['collection'],''),'source_language_code':'','synthetic_control':False}
            issues=Counter();iterator=iter(archives.samples(path,row,IC.MAX_ARCHIVE_MEMBER_SCAN,IC.EXPLORATORY_SEED,issues))
            try:
                for member,data,metadata in iterator:
                    if added+len(pending)>=limit: break
                    if not data: counts['missing_image_bytes']+=1;continue
                    sha=hashlib.sha256(data).hexdigest()
                    if sha in forbidden or sha in existing or sha in seen or sha in staged: counts['already_indexed_or_reserved']+=1;continue
                    if pipeline.reserved(member) or any(pipeline.reserved(metadata.get(k,'')) for k in ('split','gen_split')): counts['reserved_member']+=1;continue
                    try: im=archives.decode(data)
                    except (OSError,ValueError,Image.DecompressionBombError): counts['decode_issue']+=1;continue
                    record={**row,'record_id':hashlib.sha256(json.dumps([entry['path'],entry['sha256'],member,metadata.get('archive_member_offset'),sha]).encode()).hexdigest(),'container_sha256':entry['sha256'],'image_sha256':sha,'archive_member_or_row':member,'source_row_metadata':metadata,'width':im.width,'height':im.height,'source_partition':'train' if 'train' in {archives.partition(member),archives.partition(entry['path'])} else 'unassigned','partition':'unassigned','training_approved':False,'canonical_observation':False,'identity_status':'NOT_ASSIGNED','rights_status':'LOCAL_INFERENCE_ONLY','rights_evidence':{k:entry[k] for k in ('licence','source_url','attribution','approved_by')},'content_granularity':'UNVERIFIED_IMAGE','source_metadata_basis':'SOURCE_PATH_UNVERIFIED'}
                    staged.add(sha);pending.append((record,im))
                    if len(pending)>=batch_size or added+len(pending)>=limit: flush()
                flush()
            finally: iterator.close()
            counts.update(issues)
            if not archives.unchanged(path,row):raise ValueError('Source changed during inference; quarantine this queue')
        rows=[];vectors=[]
        for metadata,vector in db.execute('SELECT metadata,vector FROM records ORDER BY sha'):
            rows.append(json.loads(metadata));vectors.append(np.frombuffer(vector,dtype='<f4'))
    # Publish exports atomically; SQLite is the durable source of truth.
    if rows:
        temporary=output/'embeddings.tmp.npz';np.savez_compressed(temporary,record_ids=np.asarray([r['record_id'] for r in rows]),vectors=np.stack(vectors));temporary.replace(output/'embeddings.npz')
    temporary=output/'observations.tmp';temporary.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8');temporary.replace(output/'observations.jsonl')
    summary={'status':'EXPLORATORY_ARCHIVE_IMAGE_EMBEDDINGS','training_approved':False,'records':len(rows),'new_this_invocation':added,'protocol':protocol,'issue_counts':dict(counts),'notes':['Local inference only; no new training or observation approval. MMM index matches are skipped to avoid reprocessing, even though its profile is distinct. Resume rescans source members and skips existing hashes. Nested and unsupported source formats may remain unresolved.']}
    temporary=output/'summary.tmp';temporary.write_text(json.dumps(summary,indent=2),encoding='utf-8');temporary.replace(output/'summary.json');print(json.dumps(summary,indent=2));return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','experiments','cache','registry','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--limit',type=int,default=IC.DEFAULT_QUEUE_LIMIT);p.add_argument('--batch-size',type=int,default=IC.DEFAULT_INGESTION_BATCH_SIZE);p.add_argument('--exclude-batch',action='append',type=Path,default=[]);a=p.parse_args()
    from pictoglyphml.experiments import image_augmentation as aug
    encoder=aug.FrozenImageEncoder({'model':ex.MODEL,'revision':ex.REVISION},a.device)
    profile = frozen_profile(encoder, ex.MODEL, ex.REVISION, aug.__file__)
    run(a.root,a.experiments,a.cache,a.registry,a.output,encoder,profile,a.limit,a.batch_size,a.exclude_batch)

if __name__=='__main__':main()
