from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import sqlite3
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

from PIL import Image, ImageOps

WORKERS = 2
BATCH = 512
MAX_BYTES = 32 * 1024 * 1024
MAX_PIXELS = 60_000_000
SHA = re.compile(r'[a-f0-9]{64}')
RESERVED = set('test tests testing val valid validation dev eval evaluation holdout heldout benchmark testset valset devset'.split())
LOCAL = threading.local()


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def reserved(name):
    return bool(RESERVED.intersection(re.split(r'[^a-z0-9]+', name.lower())))


def connect(path):
    db = sqlite3.connect(path)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=FULL')
    db.executescript('''CREATE TABLE IF NOT EXISTS config(key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS excluded(sha TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS images(sha TEXT PRIMARY KEY, path TEXT NOT NULL, member TEXT NOT NULL, size INTEGER NOT NULL, collection TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', width INTEGER, height INTEGER, mode TEXT, pixel_sha TEXT, detail TEXT);
    CREATE INDEX IF NOT EXISTS images_pending ON images(status,path,member);''')
    return db


def exclude(db, reserved_file, manifests, experiments):
    with gzip.open(reserved_file, 'rt', newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 61346 or any(r['status'] != 'HASHED' or not SHA.fullmatch(r['sha256']) for r in rows) or len({r['sha256'] for r in rows}) != 47744:
        raise ValueError('Unexpected reserved hash inventory')
    db.executemany('INSERT OR IGNORE INTO excluded VALUES (?)', ((r['sha256'],) for r in rows))
    for manifest in manifests:
        with manifest.open(newline='', encoding='utf-8-sig') as stream:
            db.executemany('INSERT OR IGNORE INTO excluded VALUES (?)', ((r['sha256'],) for r in csv.DictReader(stream) if r['partition'] in {'test','validation'}))
    for path in sorted(experiments.glob('*/queue.sqlite3')):
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as source:
            if source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='records'").fetchone():
                cols = {r[1] for r in source.execute('PRAGMA table_info(records)')}
                if {'sha','vector'} <= cols:
                    db.executemany('INSERT OR IGNORE INTO excluded VALUES (?)', ((r[0],) for r in source.execute('SELECT sha FROM records WHERE length(vector)=3072') if SHA.fullmatch(r[0])))
    db.commit()


def seed(db, inventory):
    with inventory.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if not {'collection','path','member','bytes','status','sha256','indexed_profiles'} <= set(reader.fieldnames or []):
            raise ValueError('Unexpected inventory schema')
        batch = []
        for n, r in enumerate(reader, 1):
            if r['status'] == 'hashed_image' and SHA.fullmatch(r['sha256']) and not reserved(r['path']) and not reserved(r['member']):
                if r['indexed_profiles']:
                    db.execute('INSERT OR IGNORE INTO excluded VALUES (?)', (r['sha256'],))
                elif not r['member'] or r['path'].lower().endswith('.zip'):
                    size = int(r['bytes'])
                    if 0 < size <= MAX_BYTES:
                        batch.append((r['sha256'],r['path'],r['member'],size,r['collection']))
            if n % 10000 == 0:
                db.executemany('INSERT OR IGNORE INTO images(sha,path,member,size,collection) VALUES (?,?,?,?,?)',batch)
                batch.clear()
                db.commit()
            if n % 1000000 == 0:
                print(f'Inventory rows read: {n:,}', flush=True)
        db.executemany('INSERT OR IGNORE INTO images(sha,path,member,size,collection) VALUES (?,?,?,?,?)',batch)
    db.execute('DELETE FROM images WHERE sha IN (SELECT sha FROM excluded)')
    db.execute("INSERT OR REPLACE INTO config VALUES ('seeded','yes')")
    db.commit()


def source_path(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe inventory path')
    path = root.joinpath(*relative.parts)
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError('Not a regular source file')
    return path


def process(root, row):
    sha, name, member, size = row
    try:
        path = source_path(root, name)
        if member:
            stamp = (path, path.stat().st_size, path.stat().st_mtime_ns)
            if getattr(LOCAL, 'stamp', None) != stamp:
                if getattr(LOCAL, 'archive', None):
                    LOCAL.archive.close()
                LOCAL.archive = ZipFile(path)
                LOCAL.stamp = stamp
                LOCAL.members = set()
                LOCAL.duplicates = set()
                for info in LOCAL.archive.infolist():
                    if info.filename in LOCAL.members:
                        LOCAL.duplicates.add(info.filename)
                    LOCAL.members.add(info.filename)
            if member in LOCAL.duplicates or LOCAL.archive.getinfo(member).file_size != size:
                raise ValueError('Ambiguous archive member or size mismatch')
            with LOCAL.archive.open(member) as stream:
                data = stream.read(MAX_BYTES+1)
        else:
            with path.open('rb') as stream:
                data = stream.read(MAX_BYTES+1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
            return ('DEFERRED',None,None,None,None,'Source bytes differ from frozen inventory',sha)
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ValueError('Image exceeds pixel limit')
            mode = source.mode
            rgba = ImageOps.exif_transpose(source).convert('RGBA')
            background = Image.new('RGBA', rgba.size, 'white')
            background.alpha_composite(rgba)
            rgb = background.convert('RGB')
            pixel_sha = hashlib.sha256(f'{rgb.width}x{rgb.height}:RGB:'.encode()+rgb.tobytes()).hexdigest()
            return ('PROCESSED',rgb.width,rgb.height,mode,pixel_sha,None,sha)
    except (OSError,ValueError,KeyError,RuntimeError,BadZipFile,Image.DecompressionBombError) as exc:
        return ('DEFERRED',None,None,None,None,str(exc)[:500],sha)


def run(root, inventory, reserved_file, manifests, experiments, output, retry=False):
    root = root.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(root):
        raise ValueError('Output must be outside source library')
    output.mkdir(parents=True, exist_ok=True)
    identity = json.dumps({'root':str(root),'inventory':str(inventory.resolve()),'inventory_sha256':digest(inventory),'reserved_sha256':digest(reserved_file),'manifests':{str(p):digest(p) for p in manifests},'experiments':str(experiments.resolve()),'implementation_sha256':digest(Path(__file__))},sort_keys=True)
    with closing(connect(output/'processing.sqlite3')) as db:
        old = db.execute("SELECT value FROM config WHERE key='identity'").fetchone()
        if old and old[0] != identity:
            raise ValueError('Input or implementation changed; use a new output directory')
        if not old:
            db.execute("INSERT INTO config VALUES ('identity',?)",(identity,))
            db.commit()
        if not db.execute("SELECT 1 FROM config WHERE key='seeded'").fetchone():
            exclude(db,reserved_file,manifests,experiments)
            seed(db,inventory)
        if retry:
            db.execute("UPDATE images SET status='PENDING' WHERE status='DEFERRED'")
            db.commit()
        counts = Counter(dict(db.execute('SELECT status,COUNT(*) FROM images GROUP BY status')))
        print('Initial counts:',dict(counts),flush=True)
        processed = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            while rows := db.execute("SELECT sha,path,member,size FROM images WHERE status='PENDING' ORDER BY path,member LIMIT ?",(BATCH,)).fetchall():
                results = list(pool.map(lambda row: process(root,row),rows))
                db.executemany('UPDATE images SET status=?,width=?,height=?,mode=?,pixel_sha=?,detail=? WHERE sha=?',results)
                db.commit()
                processed += len(results)
                counts['PENDING'] -= len(results)
                counts.update(r[0] for r in results)
                if processed % (BATCH*10) == 0:
                    print(f'Attempted {processed:,} this invocation:',dict(counts),flush=True)
        report = {'status':'CPU_IMAGE_QA_PASS_COMPLETE','counts':dict(db.execute('SELECT status,COUNT(*) FROM images GROUP BY status')),'excluded_unique_hashes':db.execute('SELECT COUNT(*) FROM excluded').fetchone()[0],'scope':'Frozen hashed loose/ZIP images, excluding previously indexed hashes, reserved hashes and current validation/test hashes. One source locator per unique hash. No embeddings or training approval. TAR, nested, Parquet and unsupported sources not processed. DEFERRED rows need review or retry.','identity':json.loads(identity)}
        (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(report,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description='Resumable two-worker CPU image QA')
    for name in ('root','inventory','reserved','experiments','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--holdout-manifest',type=Path,action='append',required=True)
    parser.add_argument('--retry-deferred',action='store_true')
    args = parser.parse_args()
    run(args.root,args.inventory,args.reserved,args.holdout_manifest,args.experiments,args.output,args.retry_deferred)


if __name__ == '__main__':
    main()
