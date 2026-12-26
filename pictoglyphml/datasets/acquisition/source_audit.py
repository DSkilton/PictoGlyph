import argparse
import csv
import hashlib
import json
import os
import sqlite3
from collections import Counter
from pathlib import Path


def sqlite_schema(path):
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        db.execute('PRAGMA query_only=ON')
        return [{'table': name, 'schema': schema} for name,schema in db.execute("SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name")]


def parquet_schema(path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    candidates = []
    for field in schema:
        t = field.type
        if pa.types.is_struct(t) and t.get_field_index('bytes') >= 0 and t.get_field_index('path') >= 0 and (pa.types.is_binary(t.field('bytes').type) or pa.types.is_large_binary(t.field('bytes').type)):
            candidates.append(field.name)
    return {'rows':pf.metadata.num_rows,'columns':schema.names,'image_candidates':candidates,'status':'IMAGE_SCHEMA_CANDIDATE' if candidates else 'NO_RECOGNISED_IMAGE_STRUCT'}


def hash_images(path, columns, stream):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    count, missing, offset = 0, 0, 0
    for batch in pf.iter_batches(batch_size=32, columns=columns):
        for name in columns:
            array = batch.column(batch.schema.get_field_index(name))
            for i, entry in enumerate(array.to_pylist()):
                data = (entry or {}).get('bytes')
                if not data:
                    missing += 1
                    continue
                stream.write(json.dumps({'source':str(path),'row':offset+i,'column':name,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),'training_approved':False})+'\n')
                count += 1
        offset += batch.num_rows
    return count, missing


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--research',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--other-research',type=Path,action='append',default=[])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--hash-parquet',action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    totals = Counter()
    with (args.output/'sources.jsonl').open('w') as stream, (args.output/'candidate-hashes.jsonl').open('w') as hashes:
        for folder in [args.data,args.research/'annotations',args.research/'releases']:
            if not folder.is_dir():
                totals['MISSING_ROOT'] += 1
                continue
            for base, dirs, names in os.walk(folder,followlinks=False):
                dirs[:] = [d for d in dirs if d not in {'.git','__pycache__'}]
                for name in names:
                    path = Path(base)/name
                    if path.is_symlink():
                        continue
                    suffix = path.suffix.lower()
                    if suffix not in {'.parquet','.csv','.tsv','.xml','.atf','.jsonl','.json','.conllu','.txt'}:
                        continue
                    if suffix != '.parquet' and not any(k in name.lower() for k in ('manifest','transcrip','sequence','inscription','annotation','context','corpus','sign','text','line','tablet','metadata','artefact')) and suffix not in {'.xml','.atf','.conllu'}:
                        continue
                    record = {'path':str(path),'bytes':path.stat().st_size,'training_approved':False}
                    try:
                        if suffix == '.parquet':
                            record.update(parquet_schema(path))
                            if args.hash_parquet and record['image_candidates']:
                                count, missing = hash_images(path,record['image_candidates'],hashes)
                                record.update(candidate_hashes=count,missing_bytes=missing)
                                totals['HASHED_OCCURRENCES'] += count
                                totals['MISSING_BYTES'] += missing
                                hashes.flush()
                        elif suffix in {'.csv','.tsv'}:
                            with path.open(encoding='utf-8-sig',newline='') as f:
                                record['columns'] = next(csv.reader(f,delimiter='\t' if suffix=='.tsv' else ','),[])
                            record['status']='HEADER_ONLY'
                        else:
                            record['status']='CANDIDATE_FILENAME_ONLY'
                    except Exception as e:
                        record.update(status='READ_ERROR',error=str(e))
                    cols = [c.lower() for c in record.get('columns',[])]
                    record['possible_order_fields'] = [c for c in cols if any(k in c for k in ('order','position','sequence','transcrip','text','line','offset','reading'))]
                    totals[record['status']] += 1
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n')
    stores = []
    for root in [args.research,*args.other_research]:
        path = root/'experiments/mmm-siglip2-v1/embeddings.sqlite3'
        if path.is_file():
            try:
                stat = path.stat()
                stores.append({'path':str(path),'bytes':stat.st_size,'device':stat.st_dev,'inode':stat.st_ino,'tables':sqlite_schema(path)})
            except Exception as e:
                stores.append({'path':str(path),'error':str(e)})
    report={'counts':dict(totals),'mmm_stores':stores,'training_approved':False,'limitations':['Schema/filename discovery and optional byte hashing; no image decoding, rights review, sequence validation, or vector reconciliation. Candidate hashes may overlap protected or embedded images; do not use directly for training or inference. Partial hash records may exist for failed files.','SQLite schemas and inode identity do not establish numerical compatibility or overlap.']}
    (args.output/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
