"""Bounded, read-only embedding of additional writing collections."""
from __future__ import annotations

from pictoglyphml.embeddings.validation import valid_unit_vectors

from pictoglyphml.embeddings.profile import frozen_profile, shared_source_fingerprints

import argparse
import hashlib
import html
import io
import json
import os
import random
import re
import sqlite3
import stat
import sys
import time
import tarfile
import tempfile
import zipfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from pictoglyphml.configuration import ingestion as IC

from pictoglyphml.embeddings import multiscript_embeddings as base
from . import research_common as common
from . import met_screening as screening

COLLECTIONS = {
    'overnight-images-batch2': ('bangla-small', 'banglalekha', 'brahmigan', 'chinese-evolution', 'classical-hiragana', 'cretogram', 'cuneiform-ebl-2024', 'cyrillic-uppercase', 'devanagari-uci', 'dzongkha-digits', 'evobc', 'hhd-ethiopic', 'kurdish-kstrv2', 'mdiw13', 'nvidia-synthetic-control', 'persian-mphd', 'pracalit-sanskrit-newar', 'tamil-brahmi', 'urdu-handwriting'),
    'overnight-images': ('ddd-hieratic', 'greek-handwriting', 'haam-arabic', 'hhd-hebrew-v2', 'icdar2023-greek-papyri', 'namgyal-tibetan', 'syriac-htr-2025', 'openiti-makhzan-2025'),
    'scripts': ('cretan-hieroglyphic', 'indus-lipi', 'omniglot-background', 'hieratic-papyrus-dataverse', 'old-babylonian-signs', 'maya-bonn', 'maya-twkm-huggingface', 'obimd', 'paleocodage', 'elamite-deepscribe'),
}
MAX_BYTES = 32 * 1024 * 1024
MAX_PIXELS = 25_000_000
MAX_NESTED_ZIP_BYTES = 256 * 1024 * 1024
RESERVED = base.RESERVED | {'validating', 'heldout', 'benchmark', 'testset', 'validset', 'valset', 'devset', 'evaluationset'}
SCRIPT_HINTS = {'bangla-small':'Bengali','banglalekha':'Bengali','brahmigan':'Brahmi','chinese-evolution':'Han','classical-hiragana':'Hiragana','cyrillic-uppercase':'Cyrillic','devanagari-uci':'Devanagari','dzongkha-digits':'Tibetan','hhd-ethiopic':'Ethiopic','persian-mphd':'Arabic-derived','pracalit-sanskrit-newar':'Prachalit','tamil-brahmi':'Tamil Brahmi','urdu-handwriting':'Arabic-derived','ddd-hieratic':'Egyptian hieratic','greek-handwriting':'Greek','haam-arabic':'Arabic','hhd-hebrew-v2':'Hebrew','icdar2023-greek-papyri':'Greek','namgyal-tibetan':'Tibetan','syriac-htr-2025':'Syriac','cretan-hieroglyphic':'Cretan Hieroglyphic','indus-lipi':'Indus','old-babylonian-signs':'Cuneiform','elamite-deepscribe':'Cuneiform','maya-twkm-huggingface':'Maya','hieratic-papyrus-dataverse':'Egyptian hieratic'}


def kind(name):
    name = str(name).lower()
    if name.endswith(('.tar.gz','.tgz','.tar.bz2','.tbz2','.tar.xz','.txz','.tar')): return 'tar'
    if name.endswith('.zip'): return 'zip'
    if name.endswith('.parquet'): return 'parquet'
    if PurePosixPath(name).suffix in base.IMAGE_SUFFIXES: return 'image'
    return None


def tokens(name):
    return set(re.split(r'[^a-z0-9]+', str(name).casefold()))


def partition(name):
    parts = tokens(name)
    if parts & RESERVED: return 'reserved'
    if parts & {'train','training','trainset'}: return 'train'
    return 'unassigned'


def permitted(name):
    p = PurePosixPath(name.replace('\\','/'))
    return bool(p.parts) and not p.is_absolute() and '..' not in p.parts and ':' not in p.parts[0] and not any(x.startswith('.') or x == '__MACOSX' for x in p.parts)


def inventory(root, selected=None):
    root = Path(root).resolve(strict=True)
    rows, coverage = [], []
    for parent, names in COLLECTIONS.items():
        for collection in names:
            if selected and collection not in selected:
                continue
            folder = root / parent / collection
            counts = Counter()
            present = folder.is_dir()
            started = time.monotonic()
            last_report = started
            visited = 0
            collection_rows = []
            print(f'Inventory {collection}: starting', file=sys.stderr, flush=True)
            if present and folder.resolve() == folder:
                pending = [folder]
                while pending:
                    directory = pending.pop()
                    with os.scandir(directory) as entries:
                        for entry in entries:
                            visited += 1
                            now = time.monotonic()
                            if now - last_report >= 5:
                                print(f'Inventory {collection}: {visited:,} entries, {len(collection_rows):,} candidates, {now-started:.1f}s', file=sys.stderr, flush=True)
                                last_report = now
                            if entry.is_symlink():
                                continue
                            path = Path(entry.path)
                            relative = path.relative_to(folder).as_posix()
                            if not permitted(relative):
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                pending.append(path)
                                continue
                            k = kind(entry.name)
                            if k is None:
                                if path.suffix.lower() in {'.7z','.rar','.gz','.h5','.hdf5','.mat','.npz','.arrow','.csv','.svg','.pdf'} and entry.is_file(follow_symlinks=False):
                                    counts['unsupported_'+path.suffix.lower()[1:]] += 1
                                continue
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            if partition(relative) == 'reserved':
                                counts['excluded_reserved_files'] += 1
                                continue
                            metadata = entry.stat(follow_symlinks=False)
                            if not stat.S_ISREG(metadata.st_mode):
                                continue
                            info = base.source_info(collection, Path(relative))
                            language = info['source_language_code']
                            collection_rows.append({'collection':collection,'source_language_code':language,'source_script_hint':SCRIPT_HINTS.get(collection,''),'path':path.relative_to(root).as_posix(),'relative':relative,'kind':k,'size':metadata.st_size,'mtime_ns':metadata.st_mtime_ns,'group':collection+':'+(language or 'unspecified'),'synthetic_control':info['synthetic_control']})
                            counts[k] += 1
            elif present:
                print(f'Inventory {collection}: skipped linked collection', file=sys.stderr, flush=True)
            collection_rows.sort(key=lambda row: Path(row['relative']))
            rows.extend(collection_rows)
            coverage.append({'collection':collection,'present':present,**counts})
            print(f'Inventory {collection}: {visited:,} entries, {len(collection_rows):,} candidates, {time.monotonic()-started:.1f}s', file=sys.stderr, flush=True)
    return rows, coverage


def allowed_member(name, size):
    return permitted(name) and partition(name) != 'reserved' and kind(name) == 'image' and 0 < size <= MAX_BYTES


def read_limited(stream):
    data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES: raise ValueError('IMAGE_BYTE_LIMIT')
    return data


def zip_samples(z, row, limit, seed, counts, outer=None):
    members, nested = [], []
    for info in z.infolist():
        if info.is_dir(): continue
        if partition(info.filename) == 'reserved': counts['EXCLUDED_RESERVED_MEMBER'] += 1; continue
        if not permitted(info.filename) or stat.S_ISLNK(info.external_attr >> 16): continue
        if kind(info.filename) in {'zip','tar','parquet'}:
            if outer is None and row['collection'] == 'hhd-ethiopic' and PurePosixPath(info.filename).name.casefold() == 'train.zip':
                if 0 < info.file_size <= MAX_NESTED_ZIP_BYTES: nested.append(info)
                else: counts['NESTED_CONTAINER_BYTE_LIMIT'] += 1
            else: counts['NESTED_CONTAINER_UNSUPPORTED'] += 1
            continue
        if allowed_member(info.filename, info.file_size): members.append(info)
    members.sort(key=lambda x:(x.filename,x.header_offset))
    random.Random(seed).shuffle(members)
    emitted = 0
    for info in members[:limit]:
        try:
            with z.open(info) as f: data = read_limited(f)
        except (OSError, RuntimeError, ValueError, zipfile.BadZipFile, NotImplementedError): counts['ZIP_MEMBER_READ_ERROR'] += 1; continue
        metadata = {'archive_member_offset':info.header_offset}
        name = info.filename
        if outer is not None:
            metadata.update({'nested_archive_member':outer.filename,'nested_archive_offset':outer.header_offset,'nested_image_member':info.filename})
            name = outer.filename + '!/' + info.filename
        yield name, data, metadata
        emitted += 1
    for info in sorted(nested,key=lambda x:(x.filename,x.header_offset)):
        if emitted >= limit: break
        try:
            with tempfile.SpooledTemporaryFile(max_size=8*1024*1024, mode='w+b') as spool:
                with z.open(info) as stream:
                    remaining = MAX_NESTED_ZIP_BYTES + 1
                    while remaining:
                        chunk = stream.read(min(1024*1024,remaining))
                        if not chunk: break
                        spool.write(chunk); remaining -= len(chunk)
                    if remaining == 0 or spool.tell() != info.file_size: raise ValueError('Nested archive size mismatch')
                spool.seek(0)
                with zipfile.ZipFile(spool) as inner:
                    for item in zip_samples(inner,row,limit-emitted,seed,counts,outer=info):
                        yield item
                        emitted += 1
        except (OSError, RuntimeError, ValueError, zipfile.BadZipFile, NotImplementedError): counts['NESTED_CONTAINER_READ_ERROR'] += 1


def samples(path, row, limit, seed, counts):
    k = row['kind']
    if k == 'image':
        if row['size'] > MAX_BYTES: counts['IMAGE_BYTE_LIMIT'] += 1; return
        with path.open('rb') as f: yield '', read_limited(f), {}
    elif k == 'zip':
        with zipfile.ZipFile(path) as z:
            yield from zip_samples(z, row, limit, seed, counts)
    elif k == 'tar':
        emitted = 0
        with tarfile.open(path, 'r|*') as t:
            for info in t:
                if partition(info.name) == 'reserved': counts['EXCLUDED_RESERVED_MEMBER'] += 1; continue
                if kind(info.name) in {'zip','tar','parquet'}: counts['NESTED_CONTAINER_UNSUPPORTED'] += 1
                if not info.isfile() or not allowed_member(info.name, info.size): continue
                f = t.extractfile(info)
                if f is None: continue
                with f: data = read_limited(f)
                yield info.name, data, {'archive_member_offset':info.offset}
                emitted += 1
                if emitted >= limit: break
    elif k == 'parquet':
        for idx, data, metadata in base.parquet_rows(path, limit, include_metadata=True):
            if any(partition(str(metadata.get(key,''))) == 'reserved' for key in ('split','gen_split')): counts['EXCLUDED_RESERVED_ROW'] += 1; continue
            yield str(idx), data, metadata


def decode(data):
    if not data or len(data) > MAX_BYTES: raise ValueError('MISSING_OR_OVERSIZED_IMAGE')
    with Image.open(io.BytesIO(data)) as im:
        if im.width * im.height > MAX_PIXELS or im.getexif().get(274,1) != 1: raise ValueError('PIXEL_OR_ORIENTATION_LIMIT')
        return im.convert('RGB')


def unchanged(path,row):
    if path.resolve(strict=True) != path:
        return False
    metadata = path.stat()
    return stat.S_ISREG(metadata.st_mode) and metadata.st_size == row['size'] and metadata.st_mtime_ns == row['mtime_ns']


def run(root, output, encoder, profile, forbidden, fingerprints, per_group=IC.DEFAULT_SAMPLES_PER_GROUP, per_container=IC.DEFAULT_SAMPLES_PER_CONTAINER, batch_size=IC.DEFAULT_INGESTION_BATCH_SIZE, seed=IC.EXPLORATORY_SEED, selected=None):
    root,output=Path(root).resolve(strict=True),Path(output).resolve()
    if root.is_relative_to(output) or output.is_relative_to(root) or min(per_group,per_container,batch_size)<1: raise ValueError('Unsafe paths or limits')
    rows,coverage=inventory(root,selected)
    groups=defaultdict(list)
    for row in rows: groups[row['group']].append(row)
    rng=random.Random(seed)
    for group in groups.values(): rng.shuffle(group)
    protocol={'root':str(root),'profile':profile,'inventory_sha256':screening.digest(rows),'excluded_sha256':screening.digest(sorted(forbidden)),'fingerprints':fingerprints,'per_group':per_group,'per_container':per_container,'batch_size':batch_size,'seed':seed,'collections':sorted(selected or []),'implementation_sha256':common.sha(__file__),'shared_source_sha256':shared_source_fingerprints(),'base_reader_sha256':common.sha(base.__file__)}
    output.mkdir(parents=True,exist_ok=True)
    dbpath=output/'embeddings.sqlite'
    if not dbpath.exists() and any(output.iterdir()): raise ValueError('Choose a fresh output directory')
    with closing(sqlite3.connect(dbpath)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS protocol (id INTEGER PRIMARY KEY, value TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, group_id TEXT, sha TEXT UNIQUE, metadata TEXT, vector BLOB)')
        db.execute('CREATE TABLE IF NOT EXISTS completed_files (path TEXT PRIMARY KEY, issues TEXT)')
        encoded=json.dumps(protocol,sort_keys=True)
        old=db.execute('SELECT value FROM protocol WHERE id=1').fetchone()
        if old and old[0]!=encoded: raise ValueError('Resume protocol changed; choose a new output directory')
        if not old: db.execute('INSERT INTO protocol VALUES (1,?)',(encoded,)); db.commit()
        seen={r[0] for r in db.execute('SELECT sha FROM records')}
        counts=Counter(dict(db.execute('SELECT group_id,count(*) FROM records GROUP BY group_id')))
        done={r[0] for r in db.execute('SELECT path FROM completed_files')}
        for key,group in sorted(groups.items()):
            for row in group:
                if counts[key]>=per_group: break
                if row['path'] in done: continue
                path=root/row['path']
                if not unchanged(path,row): raise ValueError('Source changed: '+row['path'])
                print(f'{key}: reading {row["path"]}',flush=True)
                issues=Counter(); staged=set(); pending=[]
                container_sha=common.sha(path)
                def flush():
                    if not pending: return
                    vectors=np.asarray(encoder([x[2] for x in pending]),dtype=np.float32)
                    if not valid_unit_vectors(vectors, len(pending)): raise ValueError('Invalid embedding batch')
                    for (record,sha,_),vector in zip(pending,vectors): db.execute('INSERT INTO records VALUES (?,?,?,?,?)',(record['record_id'],key,sha,json.dumps(record,ensure_ascii=True),vector.astype('<f4').tobytes()))
                    pending.clear()
                iterator=iter(samples(path,row,per_container,seed,issues))
                try:
                    while counts[key]+len(staged)<per_group:
                        try: member,data,metadata=next(iterator)
                        except StopIteration: break
                        except (ValueError,OSError,ImportError,tarfile.TarError,zipfile.BadZipFile,RuntimeError,NotImplementedError) as exc:
                            db.rollback(); staged.clear(); pending.clear(); issues['CONTAINER_ERROR:'+type(exc).__name__]+=1; print(str(exc),flush=True); break
                        if data is None: issues['NO_IMAGE_BYTES']+=1; continue
                        sha=hashlib.sha256(data).hexdigest()
                        if sha in forbidden or sha in seen or sha in staged: issues['EXCLUDED_OR_DUPLICATE_BYTES']+=1; continue
                        try: image=decode(data)
                        except (ValueError,OSError,Image.DecompressionBombError): issues['IMAGE_DECODE_OR_LIMIT']+=1; continue
                        source_partition='train' if 'train' in {partition(row['relative']),partition(member),partition(metadata.get('split','')),partition(metadata.get('gen_split',''))} else 'unassigned'
                        record={**row,'record_id':screening.digest([row['path'],container_sha,member,metadata.get('archive_member_offset'),sha]),'container_sha256':container_sha,'archive_member_or_row':member,'source_row_metadata':metadata,'image_sha256':sha,'width':image.width,'height':image.height,'source_partition':source_partition,'partition':'unassigned','training_approved':False,'canonical_observation':False,'identity_status':'NOT_ASSIGNED','rights_status':'UNVERIFIED','content_granularity':'UNVERIFIED_IMAGE','source_metadata_basis':'COLLECTION_OR_SOURCE_PATH_UNVERIFIED'}
                        staged.add(sha); pending.append((record,sha,image))
                        if len(pending)>=batch_size: flush()
                    flush()
                finally: iterator.close()
                if not unchanged(path,row): db.rollback(); raise ValueError('Source changed during reading')
                db.execute('INSERT INTO completed_files VALUES (?,?)',(row['path'],json.dumps(issues))); db.commit(); seen.update(staged); counts[key]+=len(staged)
            print(f'{key}: {counts[key]} embeddings',flush=True)
        records=[(json.loads(m),np.frombuffer(v,dtype='<f4')) for m,v in db.execute('SELECT metadata,vector FROM records ORDER BY group_id,id')]
        issues=[{'path':path,'counts':json.loads(value)} for path,value in db.execute('SELECT path,issues FROM completed_files') if json.loads(value)]
    if records:
        np.savez_compressed(output/'embeddings.npz',vectors=np.stack([v for _,v in records]),record_ids=np.asarray([r['record_id'] for r,_ in records]))
    with (output/'observations.jsonl').open('w',encoding='utf-8') as f:
        for record,_ in records: f.write(json.dumps(record,ensure_ascii=True)+'\n')
    total_issues=Counter()
    for item in issues: total_issues.update(item['counts'])
    result={'status':'EXPLORATORY_ARCHIVE_IMAGE_EMBEDDINGS','protocol':protocol,'training_approved':False,'records':len(records),'groups':{k:counts[k] for k in sorted(groups)},'collections':coverage,'issue_counts':dict(total_issues),'notes':['Unassigned exploratory data only, even when source paths say train. No evaluation or training.','Named reserved paths and known MMM/museum hashes excluded; other hidden splits or overlapping physical artefacts are not ruled out.','ZIP members sampled deterministically; TAR members are the first eligible entries in archive order. Collection caps are not representative language or script balance.','Collection script hints and source language codes are unverified. Pages, drawings, photographs and signs are not interchangeable. No automatic observation approval.','One bounded train.zip level is supported for Ethiopic only; other nested containers, CSV pixel arrays, SVG, NPZ, MAT and 7z require separate adapters.']}
    common.write_json(output/'summary.json',result); common.write_json(output/'issues.json',issues); common.write_json(output/'inventory.json',coverage)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Archive embeddings</title><h1>Exploratory archive embeddings</h1><pre style="white-space:pre-wrap">'+html.escape(json.dumps(result,indent=2))+'</pre>',encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','cache','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--exclude-batch',action='append',type=Path,default=[]); p.add_argument('--device',default='cuda'); p.add_argument('--per-group',type=int,default=IC.DEFAULT_SAMPLES_PER_GROUP); p.add_argument('--per-container',type=int,default=IC.DEFAULT_SAMPLES_PER_CONTAINER); p.add_argument('--batch-size',type=int,default=IC.DEFAULT_INGESTION_BATCH_SIZE); p.add_argument('--seed',type=int,default=IC.EXPLORATORY_SEED); p.add_argument('--collection',action='append',choices=sorted({x for names in COLLECTIONS.values() for x in names})); p.add_argument('--inventory-only',action='store_true')
    a=p.parse_args()
    if a.inventory_only:
        rows,coverage=inventory(a.root.resolve(strict=True),a.collection); print(json.dumps({'collections':coverage,'candidate_files':len(rows)},indent=2)); return
    forbidden,fingerprints=base.excluded_hashes(a.cache,a.exclude_batch)
    encoder=base.aug.FrozenImageEncoder({'model':screening.MODEL,'revision':screening.REVISION},a.device)
    profile = frozen_profile(encoder, screening.MODEL, screening.REVISION, base.aug.__file__)
    result=run(a.root,a.output,encoder,profile,forbidden,fingerprints,a.per_group,a.per_container,a.batch_size,a.seed,a.collection)
    print(json.dumps(result,indent=2))
    if not result['records']: raise SystemExit('No embeddings generated; inspect inventory and issues')


if __name__=='__main__': main()
