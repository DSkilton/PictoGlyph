"""Bounded exploratory embeddings of existing ancient and modern writing collections."""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from . import pg_image_augmentation as aug
from . import pg_met_screening as screening
from . import pg_met_localisation as loc
from . import pg_research_common as common

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp', '.bmp'}
RESERVED = {'test', 'tests', 'testing', 'val', 'validation', 'valid', 'dev', 'eval', 'evaluation', 'holdout', 'heldout', 'held-out'}
COLLECTIONS = {
    'overnight-images-batch2': ('banglalekha', 'brahmigan', 'bullingerdb', 'catmus-medieval', 'catmus-modern', 'chinese-evolution', 'classical-hiragana', 'corpus-litterarum', 'cretogram', 'cuneiform-ebl-2024', 'cyrillic-uppercase', 'devanagari-uci', 'dzongkha-digits', 'evobc', 'hhd-ethiopic', 'kurdish-kstrv2', 'mdiw13', 'nvidia-synthetic-control', 'persian-mphd', 'pracalit-sanskrit-newar', 'tamil-brahmi', 'urdu-handwriting'),
    'overnight-images': ('ddd-hieratic', 'greek-handwriting', 'haam-arabic', 'hhd-hebrew-v2', 'icdar2023-greek-papyri'),
}
SYNTHETIC_LANGS = {'en', 'ja', 'ko', 'ru', 'zh_hans', 'zh_hant'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def source_info(collection, relative):
    tokens = {t.casefold() for part in relative.parts for t in re.split(r'[^a-zA-Z0-9]+', part)}
    split = 'reserved' if tokens & RESERVED else 'train' if any(part.casefold() in {'train', 'training'} for part in relative.parts[:-1]) else 'unassigned'
    language = ''
    century = ''
    style = ''
    if collection == 'catmus-modern':
        m = re.match(r'L<([^>]+)>\.C<([^>]+)>\.T<([^>]+)>\.', relative.name)
        if m: language, century, style = m.groups()
    elif collection == 'catmus-medieval':
        m = re.match(r'L-(.*?)\.C-(.*?)\.S-(.*?)\.', relative.name)
        if m: language, century, style = m.groups()
    elif collection == 'nvidia-synthetic-control' and relative.parts and relative.parts[0] in SYNTHETIC_LANGS:
        language = relative.parts[0]
    return {'collection': collection, 'source_partition': split, 'source_language_code': language, 'source_century_code': century, 'source_style_code': style, 'source_metadata_basis': 'FILENAME_OR_DIRECTORY_CODE_UNVERIFIED' if language else 'COLLECTION_NAME_ONLY', 'synthetic_control': collection == 'nvidia-synthetic-control', 'training_approved': False, 'canonical_observation': False, 'partition': 'unassigned'}


def inventory(root, allow_unassigned=False):
    files, coverage = [], []
    for parent, names in COLLECTIONS.items():
        for name in names:
            folder = root / parent / name
            counts = Counter()
            if folder.is_dir() and folder.resolve() == folder:
                for path in sorted(folder.rglob('*')):
                    if not path.is_file() or path.is_symlink() or path.resolve() != path: continue
                    ext = path.suffix.casefold()
                    if ext not in IMAGE_SUFFIXES | {'.parquet'}:
                        if ext in {'.zip', '.gz', '.tar', '.7z', '.rar', '.arrow', '.h5', '.hdf5', '.mat'}: counts['unsupported_container'] += 1
                        continue
                    info = source_info(name, path.relative_to(folder))
                    counts[info['source_partition'] + '_files'] += 1
                    if info['source_partition'] == 'reserved' or (info['source_partition'] == 'unassigned' and not allow_unassigned): continue
                    files.append({**info, 'path': path.relative_to(root).as_posix(), 'kind': 'parquet' if ext == '.parquet' else 'image', 'size': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns})
            coverage.append({'collection': name, 'present': folder.is_dir(), **counts})
    return files, coverage


def group(row):
    return row['collection'] + ':' + (row['source_language_code'] or 'unspecified')


def parquet_rows(path, limit, include_metadata=False):
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(path)
    names = parquet.schema_arrow.names
    candidates = [k for k in ('image', 'im', 'img', 'pixel_values', 'image_bytes') if k in names]
    if len(candidates) != 1:
        raise ValueError('Expected one supported image column; available columns: ' + ', '.join(names))
    col = candidates[0]
    fields = [k for k in ('language', 'century', 'script_type', 'writing_type', 'shelfmark', 'region', 'not_before', 'not_after', 'line_type', 'region_type', 'project', 'genre', 'gen_split', 'split') if k in names]
    columns = [col, *fields] if include_metadata else [col]
    count = 0
    for batch in parquet.iter_batches(batch_size=min(16, limit), columns=columns):
        for row in batch.to_pylist():
            if count >= limit: return
            item = row[col]
            value = item.get('bytes') if isinstance(item, dict) else item
            value = value if isinstance(value, (bytes, bytearray)) else None
            metadata = {k: row[k] for k in fields if isinstance(row.get(k), (str, int, bool))} if include_metadata else {}
            yield (count, value, metadata) if include_metadata else (count, value)
            count += 1


def image_rows(path, kind, limit):
    if kind == 'parquet': yield from parquet_rows(path, limit, include_metadata=True)
    else: yield 0, path.read_bytes(), {}


def decode(data):
    if not data: raise ValueError('No embedded image bytes; external references not fetched')
    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > 100_000_000 or image.getexif().get(274, 1) != 1: raise ValueError('Unsupported image orientation or pixel count')
        return image.convert('RGB')


def excluded_hashes(cache, batches):
    rows = common.read_csv(cache / 'split.csv')
    hashes = {r['sha256'] for r in rows if r['partition'] in {'validation','test'}}
    if not hashes: raise ValueError('No MMM reserved hashes found')
    fingerprints = {'mmm_split_sha256': common.sha(cache / 'split.csv')}
    for i, path in enumerate(batches):
        summary, q = loc.load_batch(path)
        hashes.update(r['image_sha256'] for r in q)
        fingerprints[f'museum_queue_{i}'] = summary['queue_sha256']
    return hashes, fingerprints


def run(root, output, encoder, profile, forbidden, fingerprints, per_group=200, per_shard=64, batch_size=16, seed=2026, allow_unassigned=False):
    root, output = Path(root).resolve(strict=True), Path(output).resolve()
    if output.is_relative_to(root) or root.is_relative_to(output) or min(per_group, per_shard, batch_size) < 1: raise ValueError('Unsafe output or limits')
    files, coverage = inventory(root, allow_unassigned)
    groups = defaultdict(list)
    for row in files: groups[group(row)].append(row)
    if not groups: raise ValueError('No eligible local image or parquet files; inspect corpus inventory')
    rng = random.Random(seed)
    for rows in groups.values(): rng.shuffle(rows)
    protocol = {'root': str(root), 'profile': profile, 'source_inventory_sha256': screening.digest(files), 'fingerprints': fingerprints, 'excluded_hashes_sha256': screening.digest(sorted(forbidden)), 'per_group': per_group, 'per_shard': per_shard, 'batch_size': batch_size, 'seed': seed, 'allow_unassigned': allow_unassigned, 'implementation_sha256': common.sha(__file__)}
    output.mkdir(parents=True, exist_ok=True)
    dbpath = output / 'embeddings.sqlite'
    if not dbpath.exists() and any(output.iterdir()): raise ValueError('Choose a fresh output or resume the same run')
    with closing(sqlite3.connect(dbpath)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS protocol (id INTEGER PRIMARY KEY, value TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, group_id TEXT, sha TEXT, metadata TEXT, vector BLOB)')
        db.execute('CREATE TABLE IF NOT EXISTS completed_files (path TEXT PRIMARY KEY, issues TEXT)')
        encoded = json.dumps(protocol, sort_keys=True)
        old = db.execute('SELECT value FROM protocol WHERE id=1').fetchone()
        if old and old[0] != encoded: raise ValueError('Resume protocol changed')
        if not old: db.execute('INSERT INTO protocol VALUES (1,?)', (encoded,))
        db.commit()
        seen = {x[0] for x in db.execute('SELECT sha FROM records')}
        counts = Counter(dict(db.execute('SELECT group_id,count(*) FROM records GROUP BY group_id')))
        completed = {x[0] for x in db.execute('SELECT path FROM completed_files')}
        for key, rows in sorted(groups.items()):
            for row in rows:
                if counts[key] >= per_group: break
                if row['path'] in completed: continue
                path = root / row['path']
                if path.resolve(strict=True) != path or path.stat().st_size != row['size'] or path.stat().st_mtime_ns != row['mtime_ns']: raise ValueError('Source inventory changed: ' + row['path'])
                issues, pending, staged = [], [], set()
                def flush():
                    if not pending: return
                    vectors = np.asarray(encoder([item[2] for item in pending]), dtype=np.float32)
                    if vectors.ndim != 2 or len(vectors) != len(pending) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4): raise ValueError('Invalid normalised image embeddings')
                    for (record, sha, _), vector in zip(pending, vectors):
                        db.execute('INSERT INTO records VALUES (?,?,?,?,?)', (record['record_id'],key,sha,json.dumps(record),vector.astype('<f4').tobytes()))
                    pending.clear()
                file_sha = common.sha(path)
                iterator = iter(image_rows(path, row['kind'], min(per_shard, per_group-counts[key])))
                while counts[key] + len(staged) < per_group:
                    try:
                        index, data, source_metadata = next(iterator)
                    except StopIteration:
                        break
                    except ImportError as exc:
                        raise RuntimeError('Install pyarrow in the research environment to read parquet') from exc
                    except (ValueError, OSError) as exc:
                        db.rollback(); staged.clear(); pending.clear(); issues.append({'reason':str(exc)}); break
                    try:
                        if any(str(source_metadata.get(k, '')).strip().casefold() in RESERVED for k in ('split', 'gen_split')):
                            issues.append({'row':index,'reason':'EXCLUDED_RESERVED_ROW_METADATA'}); continue
                        image = decode(data)
                        sha = hashlib.sha256(data).hexdigest()
                        if sha in forbidden or sha in seen or sha in staged:
                            issues.append({'row':index,'reason':'EXCLUDED_OR_DUPLICATE_BYTES'}); continue
                        record = {**row, 'record_id':screening.digest([row['path'],file_sha,index,sha]), 'container_sha256':file_sha, 'row_index':index, 'source_row_metadata':source_metadata, 'image_sha256':sha, 'width':image.width, 'height':image.height, 'content_granularity':'SOURCE_TEXT_LINE_UNVERIFIED' if row['collection'] in {'catmus-modern','catmus-medieval'} else 'UNVERIFIED_IMAGE_NOT_SINGLE_SIGN', 'identity_status':'NOT_ASSIGNED', 'rights_status':'UNVERIFIED'}
                        pending.append((record,sha,image)); staged.add(sha)
                    except (ValueError,OSError,Image.DecompressionBombError) as exc:
                        issues.append({'row':index,'reason':str(exc)})
                    if len(pending) >= batch_size: flush()
                flush()
                if path.stat().st_size != row['size'] or path.stat().st_mtime_ns != row['mtime_ns']: db.rollback(); raise ValueError('Source changed during processing')
                db.execute('INSERT INTO completed_files VALUES (?,?)',(row['path'],json.dumps(issues)))
                db.commit(); seen.update(staged); counts[key] += len(staged)
            print(f'{key}: {counts[key]} embeddings',flush=True)
        records = [(json.loads(m),np.frombuffer(v,dtype='<f4')) for m,v in db.execute('SELECT metadata,vector FROM records ORDER BY group_id,id')]
        issues = [{'path':p,**item} for p,value in db.execute('SELECT path,issues FROM completed_files') for item in json.loads(value)]
    if records:
        dimensions = {len(v) for _,v in records}
        if len(dimensions)!=1: raise ValueError('Embedding dimension mismatch')
        np.savez_compressed(output/'embeddings.npz', vectors=np.stack([v for _,v in records]), record_ids=np.asarray([r['record_id'] for r,_ in records]))
    with (output/'observations.jsonl').open('w',encoding='utf-8') as stream:
        for record,_ in records: stream.write(json.dumps(record,ensure_ascii=True)+'\n')
    common.write_json(output/'inventory.json',coverage)
    common.write_json(output/'issues.json',issues)
    result = {'status':'EXPLORATORY_MULTISCRIPT_IMAGE_EMBEDDINGS','training_approved':False,'protocol':protocol,'collections':coverage,'groups':dict(counts),'records':len(records),'issues':len(issues),'issue_counts':dict(Counter(item['reason'] for item in issues)), 'notes':['Source language codes are unverified filename/directory assertions; no language inferred from image or museum department.','Modern here includes historical modern-period manuscripts; synthetic controls are separate.','Only explicit train paths by default; opt-in unassigned source images are not verified split-safe. No reserved paths or known exact evaluation hashes encoded.','First bounded rows per randomly ordered parquet shard; not representative. Missing image bytes, unsupported containers and unknown schemas are not silently treated as observations.','Raw SigLIP2 image embeddings only; pages, lines and signs may differ in granularity. No symbol identities, translation, training, historical relation learning or canonical approval.','Exact duplicates within the run retain first source; near duplicates and cross-dataset artefact overlap not established.']}
    common.write_json(output/'summary.json',result)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Multiscript evidence inventory</title><style>body{font:16px system-ui;max-width:1000px;margin:40px auto;color:#263f45}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>Multiscript image evidence</h1><p>Exploratory raw embeddings; not recognised signs.</p><pre>'+html.escape(json.dumps(result,indent=2))+'</pre>',encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--exclude-batch',type=Path,action='append',default=[]);p.add_argument('--device',default='cuda');p.add_argument('--per-group',type=int,default=200);p.add_argument('--per-shard',type=int,default=64);p.add_argument('--batch-size',type=int,default=16);p.add_argument('--seed',type=int,default=2026);p.add_argument('--allow-unassigned',action='store_true')
    args=p.parse_args()
    forbidden, fingerprints=excluded_hashes(args.cache,args.exclude_batch)
    import torch, transformers
    encoder=aug.FrozenImageEncoder({'model':screening.MODEL,'revision':screening.REVISION},args.device)
    profile={'model':screening.MODEL,'revision':screening.REVISION,'device':str(encoder.device),'hardware':torch.cuda.get_device_name(encoder.device) if encoder.device.type=='cuda' else 'cpu','dtype':str(next(encoder.model.parameters()).dtype),'torch':str(torch.__version__),'transformers':transformers.__version__,'numpy':np.__version__,'pillow':Image.__version__,'encoder_sha256':common.sha(aug.__file__)}
    result = run(args.root,args.output,encoder,profile,forbidden,fingerprints,args.per_group,args.per_shard,args.batch_size,args.seed,args.allow_unassigned)
    print(json.dumps(result,indent=2))
    if not result['records']:
        raise SystemExit('No embeddings generated; inspect issues.json before continuing')


if __name__=='__main__': main()
