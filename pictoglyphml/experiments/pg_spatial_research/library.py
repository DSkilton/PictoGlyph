from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import itertools
import json
import re
import sqlite3
import tarfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from ..pg_extended_research.common import json_write, sha, verify

HASH = re.compile(r'^[0-9a-f]{64}$')
HINT = re.compile(r'(^|[/_.\-])(test|testing|heldout|holdout|reserved|benchmark|validation|val|dev)([/_.\-]|$)', re.I)
CHUNK = 20000
MAX_BYTES = 32 * 1024**2
MAX_PIXELS = 60_000_000


def records(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        yield from csv.DictReader(stream)


def relative(value):
    p = PurePosixPath(value)
    return bool(value and not p.is_absolute() and '..' not in p.parts and '\\' not in value and ':' not in value)


def connect(path):
    db = sqlite3.connect(path, timeout=60)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=NORMAL')
    return db


def manifest_protection(db, specs):
    for path, digest in specs:
        verify(path, digest)
        batch = []
        for row in records(path):
            checksum = row.get('sha256', '').lower()
            if not HASH.fullmatch(checksum):
                raise ValueError(f'Invalid protected manifest hash: {path}')
            batch.append((checksum,))
            if len(batch) == CHUNK:
                db.executemany('INSERT OR IGNORE INTO protected VALUES (?)', batch)
                batch.clear()
        db.executemany('INSERT OR IGNORE INTO protected VALUES (?)', batch)
        db.commit()


def json_strings(value):
    if isinstance(value,str):
        yield value
    elif isinstance(value,dict):
        for item in value.values():
            yield from json_strings(item)
    elif isinstance(value,list):
        for item in value:
            yield from json_strings(item)


def jsonl_protection(db,specs):
    for path,digest in specs:
        verify(path,digest)
        cnt=0
        with Path(path).open(encoding='utf8') as stream:
            for line in stream:
                if not line.strip():
                    continue
                hashes={v.lower() for v in json_strings(json.loads(line)) if HASH.fullmatch(v.lower())}
                db.executemany('INSERT OR IGNORE INTO protected VALUES (?)',((v,) for v in hashes))
                cnt+=len(hashes)
        db.commit()
        print(f'Protected JSONL {path}: {cnt:,} SHA-like values (not assumed to be image hashes)',flush=True)


def create(args):
    root = args.output.resolve()
    inventory = args.inventory.resolve(strict=True)
    data = args.data_root.resolve(strict=True)
    if root.is_relative_to(data) or root.is_relative_to(inventory.parent):
        raise ValueError('Output must be outside the image library and original inventory.')
    verify(inventory, args.inventory_sha256)
    specs = [(str(Path(p).resolve(strict=True)), h.lower()) for p, h in args.protected]
    if not specs:
        raise ValueError('Protected release manifests required.')
    review = None
    if args.source_review:
        review = [str(Path(args.source_review[0]).resolve(strict=True)), args.source_review[1].lower()]
        verify(*review)
    jsonl_specs=[(str(Path(p).resolve(strict=True)),h.lower()) for p,h in args.protected_jsonl]
    settings = {'protected_jsonl': jsonl_specs, 'source_review': review, 'inventory': str(inventory), 'inventory_sha256': args.inventory_sha256.lower(),
                'data_root': str(data), 'protected': specs, 'training_approved': False}
    root.mkdir(parents=True, exist_ok=args.resume)
    with (root / '.library.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = root / 'configuration.json'
        if config.exists():
            if json.loads(config.read_text()) != json.loads(json.dumps(settings)):
                raise ValueError('Configuration changed; use a new output.')
        else:
            json_write(config, settings)
        db = connect(root / 'library.sqlite3')
        try:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS protected (sha TEXT PRIMARY KEY) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS occurrences (n INTEGER PRIMARY KEY, sha TEXT NOT NULL, collection TEXT NOT NULL,
                path TEXT NOT NULL, member TEXT NOT NULL, bytes INTEGER NOT NULL, blocked INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS cursor (k TEXT PRIMARY KEY, v INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS qa (sha TEXT PRIMARY KEY, n INTEGER NOT NULL, status TEXT NOT NULL,
                width INTEGER, height INTEGER, reason TEXT) WITHOUT ROWID;
            """)
            manifest_protection(db, specs)
            jsonl_protection(db,jsonl_specs)
            cursor = dict(db.execute('SELECT k,v FROM cursor'))
            done = cursor.get('rows', 0)
            if not cursor.get('complete'):
                batch, prohibited = [], []
                counts = Counter()
                last = done
                for n, row in enumerate(records(inventory), 1):
                    if n <= done:
                        continue
                    last = n
                    required = {'collection','path','member','kind','bytes','status','sha256'}
                    if not required <= row.keys():
                        raise ValueError('Unexpected inventory schema.')
                    checksum = row['sha256'].lower()
                    status = row['status']
                    counts[status] += 1
                    if HASH.fullmatch(checksum):
                        path, member = row['path'], row['member']
                        invalid = not relative(path) or (bool(member) and not relative(member))
                        reserved = 'reserved' in status.casefold() or bool(HINT.search(path + '/' + member))
                        if reserved:
                            prohibited.append((checksum,))
                        if status in ('hashed_image', 'matched_image', 'matched_image_occurrences', 'reserved_image') or reserved:
                            try:
                                size = int(row['bytes'])
                            except ValueError:
                                size = 0
                            batch.append((n, checksum, row['collection'], path, member, size, int(invalid or reserved or not 0 < size <= MAX_BYTES)))
                    if n % CHUNK == 0:
                        with db:
                            db.executemany('INSERT OR IGNORE INTO occurrences VALUES (?,?,?,?,?,?,?)', batch)
                            db.executemany('INSERT OR IGNORE INTO protected VALUES (?)', prohibited)
                            db.execute("INSERT OR REPLACE INTO cursor VALUES ('rows',?)", (n,))
                        batch.clear(); prohibited.clear()
                        if n % 200000 == 0:
                            print(f'Indexed through inventory row {n:,}', flush=True)
                with db:
                    db.executemany('INSERT OR IGNORE INTO occurrences VALUES (?,?,?,?,?,?,?)', batch)
                    db.executemany('INSERT OR IGNORE INTO protected VALUES (?)', prohibited)
                    db.execute("INSERT OR REPLACE INTO cursor VALUES ('rows',?)", (last,))
                    db.execute("INSERT OR REPLACE INTO cursor VALUES ('complete',1)")
            print('Building disk-backed hash and locator indexes', flush=True)
            db.executescript("""
                CREATE INDEX IF NOT EXISTS occurrence_hash ON occurrences(sha);
                CREATE INDEX IF NOT EXISTS occurrence_path ON occurrences(path,member);
                CREATE TABLE IF NOT EXISTS candidates (sha TEXT PRIMARY KEY,n INTEGER NOT NULL) WITHOUT ROWID;
            """)
            if not dict(db.execute('SELECT k,v FROM cursor')).get('candidates'):
                with db:
                    db.execute('DELETE FROM candidates')
                    db.execute('''INSERT INTO candidates SELECT o.sha, MIN(o.n) FROM occurrences o
                        WHERE o.blocked=0 AND NOT EXISTS(SELECT 1 FROM protected p WHERE p.sha=o.sha) GROUP BY o.sha''')
                    db.execute("INSERT OR REPLACE INTO cursor VALUES ('candidates',1)")
            db.execute('CREATE INDEX IF NOT EXISTS candidate_n ON candidates(n)')
            db.execute('CREATE TABLE IF NOT EXISTS qa_paths (path TEXT PRIMARY KEY, done INTEGER DEFAULT 0) WITHOUT ROWID')
            db.execute('CREATE INDEX IF NOT EXISTS qa_paths_done ON qa_paths(done,path)')
            if not dict(db.execute('SELECT k,v FROM cursor')).get('qa_paths'):
                with db:
                    db.execute('INSERT OR IGNORE INTO qa_paths(path) SELECT DISTINCT o.path FROM candidates c JOIN occurrences o ON o.n=c.n')
                    db.execute("INSERT OR REPLACE INTO cursor VALUES ('qa_paths',1)")
            report(db, root)
        finally:
            db.close()


def report(db, root):
    scalar = lambda query: db.execute(query).fetchone()[0]
    values = {'inventory_rows': dict(db.execute('SELECT k,v FROM cursor')).get('rows', 0),
              'indexed_occurrences': scalar('SELECT COUNT(*) FROM occurrences'),
              'unique_hashes_indexed': scalar('SELECT COUNT(DISTINCT sha) FROM occurrences'),
              'protected_hashes_in_index': scalar('SELECT COUNT(DISTINCT o.sha) FROM occurrences o JOIN protected p ON p.sha=o.sha'),
              'unique_unprotected_candidates': scalar('SELECT COUNT(*) FROM candidates'),
              'qa': dict(db.execute('SELECT status,COUNT(*) FROM qa GROUP BY status')),
              'training_approved': 0, 'reserved_test_evaluated': False,
              'note': 'Exact and conservative name-based exclusion only; no rights, group/near-duplicate or training approval implied.'}
    json_write(root / 'summary.json', values)
    with (root / 'collection-review.csv.tmp').open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['collection','candidate_unique_hashes','qa_pass','training_approved','review_required'])
        query = '''SELECT o.collection, COUNT(*), SUM(CASE WHEN q.status='PASS' THEN 1 ELSE 0 END)
            FROM candidates c JOIN occurrences o ON o.n=c.n LEFT JOIN qa q ON q.sha=c.sha GROUP BY o.collection ORDER BY COUNT(*) DESC'''
        for collection, n, passed in db.execute(query):
            writer.writerow([collection,n,passed,'false','Rights, publisher splits, group identity and near-duplicate/protected review'])
    (root / 'collection-review.csv.tmp').replace(root / 'collection-review.csv')
    review=json.loads((root/'configuration.json').read_text()).get('source_review')
    if review:
        verify(*review)
        with (root/'source-review-progress.csv.tmp').open('w',newline='',encoding='utf8') as stream:
            writer=None
            for row in records(review[0]):
                path=row['path']
                counts=db.execute('''SELECT COUNT(DISTINCT o.sha),COUNT(DISTINCT CASE WHEN q.status='PASS' THEN o.sha END)
                    FROM occurrences o JOIN candidates c ON c.sha=o.sha LEFT JOIN qa q ON q.sha=o.sha WHERE o.path=? AND o.blocked=0''',(path,)).fetchone()
                row.update(audited_unique_candidates=counts[0],qa_pass=counts[1],library_training_approved='false')
                if writer is None:
                    writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
                writer.writerow(row)
        (root/'source-review-progress.csv.tmp').replace(root/'source-review-progress.csv')
    print(json.dumps(values, indent=2), flush=True)


def read_bounded(stream, expected):
    if not 0 < expected <= MAX_BYTES:
        raise ValueError('Image byte limit')
    value = stream.read(expected + 1)
    if len(value) != expected:
        raise ValueError('Image byte count mismatch')
    return value


def inspect(content, checksum):
    from PIL import Image, ImageOps
    if hashlib.sha256(content).hexdigest() != checksum:
        return ('HASH_MISMATCH', None, None, 'Inventory digest differs')
    try:
        with Image.open(io.BytesIO(content)) as image:
            w, h = image.size
            if min(w, h) < 8 or w * h > MAX_PIXELS:
                return ('SIZE_EXCLUDED', w, h, 'Dimension policy')
            image.verify()
        with Image.open(io.BytesIO(content)) as image:
            grey = ImageOps.exif_transpose(image).convert('L')
            low, high = grey.getextrema()
            if high - low < 5:
                return ('LOW_CONTRAST', w, h, 'Nearly uniform grayscale')
        return ('PASS', w, h, '')
    except Exception as exc:
        return ('DECODE_ERROR', None, None, str(exc)[:250])


def scan_container(path, items):
    pending = {member: (checksum, n, size) for checksum,n,member,size in items}
    if len(pending) != len(items):
        for checksum,n,member,size in items:
            yield (checksum,n,'AMBIGUOUS_MEMBER',None,None,'Duplicate locator')
        return
    def process(member, stream):
        checksum,n,size = pending.pop(member)
        try:
            return (checksum,n,*inspect(read_bounded(stream,size),checksum))
        except Exception as exc:
            return (checksum,n,'READ_ERROR',None,None,str(exc)[:250])
    if not path.is_file():
        pass
    elif '' in pending and len(pending) == 1:
        with path.open('rb') as stream:
            yield process('', stream)
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = Counter(info.filename for info in archive.infolist())
            for name in list(pending):
                if names[name] != 1:
                    continue
                with archive.open(name) as stream:
                    yield process(name, stream)
    elif path.name.lower().endswith(('.tar','.tar.gz','.tgz','.tar.bz2','.tbz2','.tar.xz','.txz')):
        with tarfile.open(path, 'r|*') as archive:
            for item in archive:
                if item.isfile() and item.name in pending:
                    with archive.extractfile(item) as stream:
                        yield process(item.name, stream)
                if not pending:
                    break
    for member,(checksum,n,size) in pending.items():
        yield (checksum,n,'UNREADABLE_LOCATOR',None,None,'Missing, unsupported or ambiguous member')


def qa(args):
    root = args.output.resolve()
    cfg = json.loads((root/'configuration.json').read_text())
    data = Path(cfg['data_root']).resolve(strict=True)
    with (root/'.library.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = connect(root/'library.sqlite3')
        try:
            if not dict(db.execute('SELECT k,v FROM cursor')).get('candidates'):
                raise ValueError('Complete index first.')
            count = 0
            if (root/'PAUSE').exists():
                print('Pause requested; no work started.',flush=True)
                return
            while args.limit is None or count < args.limit:
                selected=db.execute('SELECT path FROM qa_paths WHERE done=0 ORDER BY path LIMIT 1').fetchone()
                if not selected:
                    break
                locator=selected[0]
                sql="""SELECT c.sha,o.n,o.member,o.bytes FROM occurrences o JOIN candidates c ON c.n=o.n
                    LEFT JOIN qa q ON q.sha=c.sha WHERE o.path=? AND q.sha IS NULL ORDER BY o.member"""
                items=db.execute(sql, (locator,)).fetchall()
                if not items:
                    with db:
                        db.execute('UPDATE qa_paths SET done=1 WHERE path=?',(locator,))
                    continue
                complete=args.limit is None or len(items)<=args.limit-count
                if not complete:
                    items=items[:args.limit-count]
                path=(data/locator).resolve()
                results=[];already=set()
                def commit():
                    nonlocal count
                    if results:
                        with db:
                            db.executemany('INSERT INTO qa VALUES (?,?,?,?,?,?)',results)
                        count+=len(results);results.clear()
                        if count % 1000 == 0 or len(items)>1000:
                            print(f'QA committed {count:,} unique candidates this invocation',flush=True)
                if not path.is_relative_to(data):
                    results.extend((checksum,n,'INVALID_PATH',None,None,'Outside data root') for checksum,n,member,size in items)
                else:
                    try:
                        for result in scan_container(path,items):
                            results.append(result); already.add(result[0])
                            if len(results)>=CHUNK:
                                commit()
                                if (root/'PAUSE').exists():
                                    break
                    except Exception as exc:
                        results.extend((checksum,n,'READ_ERROR',None,None,str(exc)[:250]) for checksum,n,member,size in items if checksum not in already)
                commit()
                if (root/'PAUSE').exists():
                    break
                if complete:
                    with db:
                        db.execute('UPDATE qa_paths SET done=1 WHERE path=?',(locator,))
            report(db,root)
        finally:
            db.close()


def main():
    p=argparse.ArgumentParser(description='Disk-backed library preparation; never approves or trains.')
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('index')
    q.add_argument('--inventory',type=Path,required=True)
    q.add_argument('--inventory-sha256',required=True)
    q.add_argument('--data-root',type=Path,required=True)
    q.add_argument('--protected',nargs=2,action='append',required=True,metavar=('MANIFEST','SHA256'))
    q.add_argument('--protected-jsonl',nargs=2,action='append',default=[],metavar=('JSONL','SHA256'))
    q.add_argument('--source-review',nargs=2,metavar=('CSV','SHA256'))
    q.add_argument('--resume',action='store_true')
    q=sub.add_parser('qa');q.add_argument('--limit',type=int)
    sub.add_parser('report')
    for q in sub.choices.values():
        q.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='index':
        create(a)
    elif a.command=='qa':
        if a.limit is not None and a.limit<1:
            p.error('Limit must be positive')
        qa(a)
    else:
        db=connect(a.output/'library.sqlite3')
        try:
            report(db,a.output)
        finally:
            db.close()


if __name__=='__main__':
    main()
