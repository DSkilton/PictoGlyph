from __future__ import annotations
from collections import Counter, deque
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
import time
import zipfile

SOURCES = (
    ('old-babylonian-signs','ancient','sign_crops.zip','md5','9252f452eb9dc2a543d8ef87024d3229','CC BY 4.0','https://doi.org/10.5281/zenodo.18335468','Smidt, Goddeeris, Goossens, De Graef, Hameeuw and Verwimp (2026)'),
    ('evobc','ancient','Data-EN.zip','sha256','c241a53b4409be003d85a1ad6685a5bed64402a5d79f23d44f219d2869cb3c72','CC BY-NC-SA 4.0','https://huggingface.co/datasets/HaisuGuan/EVOBC/blob/main/Data-EN.zip','Guan et al. (2024), EVOBC, arXiv:2401.12467'),
    ('evobc','ancient','Data-CN.zip','sha256','0bf7ba5925e54b541af225fb71d5752229d331a66fd2f890ff9ba6665fbfe021','CC BY-NC-SA 4.0','https://huggingface.co/datasets/HaisuGuan/EVOBC/blob/main/Data-CN.zip','Guan et al. (2024), EVOBC, arXiv:2401.12467'),
    ('classical-hiragana','historical','Jibo-labeled Hentaigana Image Dataset.zip','md5','fa49df49868436c6bbb2bf3996e62d8c','CC BY-SA 4.0','https://doi.org/10.5281/zenodo.18765466','Zeng, Chau and Atkins (2026); Nihon kotenseki kuzushiji dataset (NIJL and others, CODH processing), doi:10.20676/00000340'),
    ('arabic-nicaea-digits','historical','UrbanOccupationsOETR_hdr_Nicaea_6k_dataset_blackwhite_64.zip','md5','9abe3c15ff4e4490185bac46a2e725f6','CC BY 4.0','https://doi.org/10.5281/zenodo.7073677','Can and Kabadayi (2022), Nicaea; doi:10.1109/BigData50022.2020.9378445'),
    ('arabic-nicaea-digits','historical','UrbanOccupationsOETR_hdr_Nicaea_6k_dataset_blackwhite_28.zip','md5','af2a110421b1dfe425810459137e3ccb','CC BY 4.0','https://doi.org/10.5281/zenodo.7073677','Can and Kabadayi (2022), Nicaea; doi:10.1109/BigData50022.2020.9378445'),
    ('persian-phdd','modern','train.zip','md5','a9d21b0a4e6a635493f4960b2a69abd0','CC BY 4.0','https://doi.org/10.5281/zenodo.17914718','Aliyari Boroujeni, Rostami, Asgari and Zare (2025), PHDD training archive'),
)
DIMENSION = 768
MAX_BYTES = 32 * 1024 * 1024
GIB = 1024 ** 3
RESERVED = set('test tests testing val valid validation dev eval evaluation holdout heldout benchmark validating testset validset valset devset evaluationset'.split())
SHA = re.compile(r'^[a-f0-9]{64}$')


def log(*args): print(*args, flush=True)
def canonical(value): return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)
def digest(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def stamp(path):
    s=path.stat(); return (s.st_size,s.st_mtime_ns)
def reserved(name): return bool(RESERVED & set(re.split(r'[^a-z0-9]+',str(name).casefold())))
def safe_path(root, relative):
    p=PurePosixPath(relative)
    if p.is_absolute() or '..' in p.parts: raise ValueError('Unsafe audit path')
    candidate=root.joinpath(*p.parts)
    if candidate.resolve(strict=True)!=candidate or not candidate.is_file(): raise ValueError('Symlink or missing source')
    return candidate

def read_audit(path):
    names={s[2] for s in SOURCES}; candidates={}; stats=Counter(); before=stamp(path)
    with path.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f)
        if not {'collection','path','member','kind','bytes','status','sha256'} <= set(reader.fieldnames or []): raise ValueError('Unexpected inventory schema')
        for i,row in enumerate(reader,1):
            rel=row['path']
            if row['status']=='hashed_image': stats[row['collection']]+=1
            if PurePosixPath(rel).name in names and row['status']=='hashed_image' and row['member'] and SHA.fullmatch(row['sha256']) and not reserved(rel) and not reserved(row['member']):
                candidates.setdefault(rel,[]).append((row['member'],row['sha256'],int(row['bytes'])))
            if i%1000000==0: log(f'Audit rows read: {i:,}; no image reads')
    if stamp(path)!=before: raise ValueError('Inventory changed during scan')
    return candidates,stats

def verify_sources(root,candidates,reviewer,noncommercial):
    approved=[]; selected=set()
    for collection,era,name,algorithm,expected,licence,url,attribution in SOURCES:
        if collection in selected: continue
        if 'NC' in licence and not noncommercial:
            log('SKIP noncommercial source without explicit scope:',collection); continue
        paths=sorted(p for p in candidates if PurePosixPath(p).name==name)
        for rel in paths:
            try:
                path=safe_path(root,rel); old=stamp(path)
                log('Verifying exact local publisher archive:',rel)
                h=hashlib.new(algorithm); sha=hashlib.sha256()
                with path.open('rb') as f:
                    while block:=f.read(8*1024*1024): h.update(block); sha.update(block)
                if h.hexdigest()!=expected or stamp(path)!=old:
                    log('SKIP checksum mismatch or changed archive:',rel); continue
                entry={'collection':collection,'era':era,'path':rel,'sha256':sha.hexdigest(),'decision':'APPROVED_LOCAL','licence':licence,'source_url':url,'attribution':attribution,'approved_by':reviewer,'published_'+algorithm:expected,'notes':'Local exploratory inference only; preserve attribution and applicable NC/SA conditions; no training approval.'}
                approved.append((entry,path,old,candidates[rel]));selected.add(collection)
                log('MATCH',collection,f'{len(candidates[rel]):,} audited image occurrences');break
            except (OSError,ValueError) as exc: log('SKIP',rel,str(exc))
        if collection not in selected: log('No verified local candidate:',collection,name)
    return approved

def interleave(groups):
    """Four historical/ancient turns per modern turn while both remain; ancient first."""
    old=deque(groups.get('ancient',[])+groups.get('historical',[])); modern=deque(groups.get('modern',[])); turns=0
    while old or modern:
        queue=modern if modern and (not old or turns%5==4) else old
        item=queue.popleft()
        try: yield next(item);queue.append(item);turns+=1
        except StopIteration: pass


def archive_batches(entry,path,original,rows,seen,forbidden,batch_size,deadline,issues,decode):
    from PIL import Image
    with zipfile.ZipFile(path) as z:
        names=Counter(i.filename for i in z.infolist()); batch=[]; pending=set()
        for member,sha,size in rows:
            if time.monotonic()>=deadline: break
            if sha in seen or sha in forbidden or sha in pending: continue
            if names[member]!=1 or size<1 or size>MAX_BYTES:
                issues['ambiguous_or_size_excluded']+=1; continue
            info=z.getinfo(member)
            if info.file_size!=size: raise ValueError(f'Audit size mismatch: {path} :: {member}')
            with z.open(info) as f: data=f.read(MAX_BYTES+1)
            if len(data)!=size or hashlib.sha256(data).hexdigest()!=sha: raise ValueError(f'Audit image hash mismatch: {path} :: {member}')
            try:
                image=decode(data)
            except (OSError,ValueError,Image.DecompressionBombError): issues['decode_issue']+=1;continue
            record={'collection':entry['collection'],'era_source_hint':entry['era'],'path':entry['path'],'relative':path.name,'kind':'zip','size':original[0],'mtime_ns':original[1],'group':entry['collection'],'source_script_hint':{'old-babylonian-signs':'Cuneiform','evobc':'Chinese historical scripts','classical-hiragana':'Hiragana','arabic-nicaea-digits':'Arabic','persian-phdd':'Persian Arabic script'}.get(entry['collection'],''),'source_language_code':'','synthetic_control':False,'record_id':hashlib.sha256(canonical([entry['path'],entry['sha256'],member,info.header_offset,sha]).encode()).hexdigest(),'container_sha256':entry['sha256'],'image_sha256':sha,'archive_member_or_row':member,'source_row_metadata':{'archive_member_offset':info.header_offset,'source_class_path_hint':PurePosixPath(member).parent.name},'width':image.width,'height':image.height,'source_partition':'train' if 'train' in [v.casefold() for v in PurePosixPath(member).parts] or (entry['collection']=='persian-phdd' and path.name=='train.zip') else 'unassigned','partition':'unassigned','training_approved':False,'canonical_observation':False,'identity_status':'NOT_ASSIGNED','rights_status':'LOCAL_INFERENCE_ONLY','rights_evidence':{k:entry[k] for k in ('licence','source_url','attribution','approved_by')},'content_granularity':'UNVERIFIED_IMAGE','source_metadata_basis':'AUDITED_IMAGE_BYTES_AND_UNVERIFIED_PATH_HINTS'}
            batch.append((sha,record,image));pending.add(sha)
            if len(batch)>=batch_size:
                if stamp(path)!=original: raise ValueError('Source archive changed')
                yield batch;batch=[];pending=set()
        if batch:
            if stamp(path)!=original: raise ValueError('Source archive changed')
            yield batch
        if stamp(path)!=original: raise ValueError('Source archive changed')

def known_queue_hashes(exp,output):
    seen=set()
    for path in sorted(exp.glob('*/queue.sqlite3')):
        if path.resolve()==(output/'queue.sqlite3').resolve(): continue
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
            for sha, in db.execute('SELECT sha FROM records'):
                if not SHA.fullmatch(sha): raise ValueError(f'Invalid existing checksum: {path}')
                seen.add(sha)
    return seen

def atomic_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+'\n');tmp.replace(path)
