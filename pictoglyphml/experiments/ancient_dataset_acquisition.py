"""Download reviewed ancient-script archives with publisher checksums and local provenance."""
import argparse
import fcntl
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path('/mnt/i/PictoGlyph/data/research-datasets')
GIB = 1024 ** 3
SOURCES = {
    'ebl-annotated-signs-2025': ('zenodo', '17949595', 'cc-by-nc-4.0', 'https://doi.org/10.5334/johd.503'),
    'maicubeda-ht': ('dataverse', 'doi:10.11588/DATA/8TCR5C', 'cc-by-sa-4.0', 'https://doi.org/10.11588/DATA/8TCR5C'),
}


def json_request(url):
    """Read a bounded public repository metadata response."""
    with urlopen(Request(url, headers={'User-Agent':'PictoGlyph research acquisition', 'Accept':'application/json'}), timeout=60) as response:
        payload = response.read(20 * 1024 * 1024 + 1)
    if len(payload) > 20 * 1024 * 1024:
        raise ValueError('Repository metadata exceeded size limit')
    return json.loads(payload)


def license_id(value):
    """Recognise the two explicitly reviewed Creative Commons licences."""
    text = str(value or '').lower().strip().rstrip('/')
    for code, url, title in [('cc-by-nc-4.0','/licenses/by-nc/4.0','creative commons attribution-noncommercial 4.0 international'),('cc-by-sa-4.0','/licenses/by-sa/4.0','creative commons attribution-sharealike 4.0 international')]:
        if text == code or text.endswith(url) or text == title:
            return code
    return None


def safe_name(value):
    """Reject file names that could escape the destination or collide on Windows."""
    if not isinstance(value, str) or not value or value in ('.','..') or value.endswith((' ','.')) or re.search(r'[<>:"/\\|?*\x00-\x1f]',value) or value.split('.')[0].upper() in {'CON','PRN','AUX','NUL',*(f'COM{i}' for i in range(1,10)),*(f'LPT{i}' for i in range(1,10))}:
        raise ValueError(f'Unsafe repository filename: {value!r}')
    return value


def item(name, size, algorithm, checksum, url):
    """Require a publisher size and digest before accepting a payload."""
    name=safe_name(name)
    algorithm=str(algorithm).lower().replace('-','')
    lengths={'md5':32,'sha1':40,'sha256':64,'sha512':128}
    if type(size) is not int or size <= 0 or algorithm not in lengths or not isinstance(checksum,str) or not re.fullmatch(r'[0-9a-fA-F]{'+str(lengths[algorithm])+'}',checksum):
        raise ValueError(f'Unconfirmed file identity: {name}')
    return dict(name=name,size=size,algorithm=algorithm,checksum=checksum.lower(),url=url)


def build_plan(source, get_json=json_request):
    """Inspect the fixed repository record and fail closed on changed rights."""
    kind, identifier, expected, citation=SOURCES[source]
    if kind=='zenodo':
        metadata=get_json(f'https://zenodo.org/api/records/{identifier}')
        meta=metadata['metadata']
        if str(metadata.get('id')) != identifier or (meta.get('access_right')!='open' and metadata.get('access',{}).get('files')!='public'):
            raise ValueError('Zenodo record identity or open access not confirmed')
        licence=license_id(meta.get('license',{}).get('id'))
        files=[]
        for f in metadata.get('files',[]):
            algorithm, checksum=f['checksum'].split(':',1)
            files.append(item(f['key'],f['size'],algorithm,checksum,f'https://zenodo.org/records/{identifier}/files/{quote(f["key"],safe="")}?download=1'))
        version=str(identifier)
    else:
        base='https://heidata.uni-heidelberg.de'
        metadata=get_json(f'{base}/api/datasets/:persistentId/?persistentId={quote(identifier,safe="")}&version=1.0')
        data=metadata['data']; v=data['latestVersion']
        if data.get('persistentId')!=identifier or v.get('versionState')!='RELEASED' or (v.get('versionNumber'),v.get('versionMinorNumber'))!=(1,0):
            raise ValueError('Dataverse version 1.0 not confirmed')
        licence=license_id(v.get('license',{}).get('uri') or v.get('license',{}).get('name'))
        files=[]
        for f in v.get('files',[]):
            d=f['dataFile']; fid=d['id']
            if f.get('restricted') or type(fid) is not int or fid<=0:
                raise ValueError('Restricted or invalid file in repository')
            name=safe_name(f.get('label') or d['filename'])
            files.append(item(f'{fid}-{name}',d['filesize'],d['checksum']['type'],d['checksum']['value'],f'{base}/api/access/datafile/{fid}'))
        version='1.0'
    if licence!=expected:
        raise ValueError(f'Repository licence {licence!r} does not match reviewed {expected}; manual review required')
    if not files or len({f['name'].casefold() for f in files})!=len(files):
        raise ValueError('Empty or ambiguous repository file list')
    return dict(source=source,identifier=identifier,version=version,licence=licence,citation=citation,files=files,repository_metadata=metadata,trainingDataApproved=False,databaseImportApproved=False)


def verify(path, f):
    """Compare size and publisher digest, then return a local SHA-256."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size!=f['size']:
        raise ValueError(f'Invalid file or size: {path}')
    published=hashlib.new(f['algorithm']); local=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):
            published.update(block);local.update(block)
    if published.hexdigest()!=f['checksum']:
        raise ValueError(f'Publisher checksum mismatch: {path}')
    return local.hexdigest()


def save_json(path, value):
    """Publish a provenance sidecar without silently replacing a different record."""
    if path.is_symlink(): raise ValueError('Symlinked provenance')
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=value: raise ValueError(f'Existing provenance differs: {path}')
        return
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False)


def acquire(plan, root, budget, reserve):
    """Acquire the reviewed files only, retaining partial files on failure."""
    folder=root/plan['source']
    if folder.is_symlink():raise ValueError('Symlinked destination')
    folder.mkdir(exist_ok=True)
    plan_path=folder/'plan.json'
    if plan_path.is_symlink():raise ValueError('Symlinked plan')
    if plan_path.exists():
        previous=json.loads(plan_path.read_text(encoding='utf-8'))
        if {k:v for k,v in previous.items() if k!='repository_metadata'}!={k:v for k,v in plan.items() if k!='repository_metadata'}:raise ValueError('Saved plan differs; review before continuing')
    else:save_json(plan_path,plan)
    for f in plan['files']:
        path=folder/f['name'];part=folder/(f['name']+'.part');side=folder/(f['name']+'.acquisition.json')
        if any(p.is_symlink() for p in (path,part,side)):raise ValueError('Symlinked download path')
        if not path.exists():
            if side.exists():raise ValueError('Provenance exists without payload')
            if f['size']>budget or shutil.disk_usage(folder).free<reserve+f['size']:raise ValueError('Download budget or disk reserve exceeded')
            if part.exists() and (not part.is_file() or part.stat().st_size>f['size']):raise ValueError('Invalid partial download')
            print(f"Downloading {plan['source']} / {f['name']} ({f['size']:,} bytes)",flush=True)
            if not part.exists() or part.stat().st_size!=f['size']:
                subprocess.run(['curl','--fail','--location','--proto','=https','--proto-redir','=https','--retry','3','--connect-timeout','30','--speed-limit','1024','--speed-time','120','--max-filesize',str(f['size']),'--continue-at','-','--output',str(part),f['url']],check=True)
            verify(part,f)
            if path.exists():raise ValueError('Destination appeared during download')
            part.rename(path);budget-=f['size']
        sha=verify(path,f)
        record=dict(source=plan['source'],identifier=plan['identifier'],version=plan['version'],licence=plan['licence'],citation=plan['citation'],file=f,sha256=sha,trainingDataApproved=False,databaseImportApproved=False)
        if side.exists():
            old=json.loads(side.read_text(encoding='utf-8'));record['verified_at_utc']=old.get('verified_at_utc')
        else:record['verified_at_utc']=datetime.now(timezone.utc).isoformat()
        save_json(side,record)
        print(f'VERIFIED {path} sha256={sha}',flush=True)
    return budget


def main():
    """Preview public records, then explicitly enable research-only downloads."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--ids',nargs='+',choices=sorted(SOURCES),default=list(SOURCES))
    p.add_argument('--execute',action='store_true');p.add_argument('--include-noncommercial',action='store_true')
    p.add_argument('--max-total-gib',type=int,default=60);p.add_argument('--reserve-gib',type=int,default=50)
    a=p.parse_args()
    if a.max_total_gib<1 or a.reserve_gib<1:p.error('Positive size limits required')
    if a.execute and 'ebl-annotated-signs-2025' in a.ids and not a.include_noncommercial:p.error('Explicit --include-noncommercial required for eBL')
    plans=[];failed=False
    for source in dict.fromkeys(a.ids):
        try:
            plan=build_plan(source);plans.append(plan)
            print(json.dumps({k:v for k,v in plan.items() if k!='repository_metadata'},indent=2),flush=True)
        except Exception as exc:
            failed=True;print(f'DEFERRED {source}: {exc}',file=sys.stderr,flush=True)
    if not a.execute:
        print('PREVIEW ONLY: no files written. SigLA and Maya Codex require separate source review.')
        return int(failed)
    if not plans:return 1
    root=a.root.absolute()
    if not root.is_dir() or any(p.is_symlink() for p in (root,*root.parents)):p.error('Existing non-symlinked data root required')
    folder=root/'ancient-batch3'
    if folder.is_symlink():p.error('Symlinked batch destination')
    folder.mkdir(exist_ok=True)
    lock=folder/'.acquisition.lock'
    if lock.is_symlink():p.error('Symlinked lock')
    budget=a.max_total_gib*GIB
    with lock.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for plan in plans:
            try:budget=acquire(plan,folder,budget,a.reserve_gib*GIB)
            except Exception as exc:
                failed=True;print(f'DEFERRED {plan["source"]}: {exc}',file=sys.stderr,flush=True)
                break
    print('No archives extracted; no training approval granted.')
    return int(failed)


if __name__=='__main__':raise SystemExit(main())
