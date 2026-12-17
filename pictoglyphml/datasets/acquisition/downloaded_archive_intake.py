"""Record hashes and bounded structural inspection of explicitly selected downloads."""
import argparse
import json
from collections import Counter
from pathlib import Path
from pictoglyphml.experiments.inventory_common import new_output, finish, digest, stamp, write_csv
from pictoglyphml.datasets.acquisition.source_schema_inspection import describe
from pictoglyphml.experiments.visualisation_charts import FigureCollection


def inspect_file(path):
    """Hash a stable local download and inspect its structure without extracting it."""
    path=Path(path).resolve(strict=True)
    if not path.is_file(): raise ValueError('Select a file, not a directory')
    before=stamp(path); sha=digest(path); error=None
    try:
        if path.suffix.lower()=='.parquet':
            import pyarrow.parquet as pq
            with path.open('rb') as stream:
                file=pq.ParquetFile(stream); info={'type':'parquet','rows':file.metadata.num_rows,'columns':str(file.schema_arrow)}
        elif path.suffix.lower()=='.geojson':
            with path.open('rb') as stream: sample=stream.read(1024*1024)
            info={'type':'geojson','sample_bytes':len(sample),'note':'GeoJSON contents not fully parsed'}
        else: info=describe(path)
    except Exception as exc:
        info=None;error=f'{type(exc).__name__}: {exc}'
    if stamp(path)!=before: raise ValueError(f'Download changed while inspecting: {path}')
    return dict(path=str(path),filename=path.name,bytes=before['size'],sha256=sha,structure=info,error=error,dataset_identity='UNCONFIRMED',rights_status='NOT_ASSESSED',trainingDataApproved=False,databaseImportApproved=False)


def analyse(sources,output):
    """Make a read-only receipt for archives and companion metadata files."""
    sources=[Path(p).resolve(strict=True) for p in sources]
    if len(set(sources))!=len(sources): raise ValueError('Repeated download path')
    rows=[]
    for path in sources:
        print(f'Hashing and inspecting {path}',flush=True);rows.append(inspect_file(path))
    output=new_output(output,*sources)
    (output/'download_receipts.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    write_csv(output/'downloads.csv',['filename','bytes','sha256','dataset_identity','rights_status','error'],((r['filename'],r['bytes'],r['sha256'],r['dataset_identity'],r['rights_status'],r['error']) for r in rows))
    f=FigureCollection(output);f.bars('download_sizes','Downloaded file sizes',[r['filename'] for r in rows],{'MiB':[r['bytes']/1024**2 for r in rows]},ylabel='MiB')
    return finish(output,f,'Download intake',['No archive extracted, no publisher scripts executed and no source files changed. Archive listing may be bounded. SHA-256 is calculated locally; it is not a publisher authenticity check. Confirm source identity and rights before extraction or training.'],dict(files=len(rows),bytes=sum(r['bytes'] for r in rows),errors=sum(r['error'] is not None for r in rows),code_sha256=digest(__file__)))


def main():
    """Inspect a list of explicitly selected files."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();analyse(a.source,a.output)


if __name__=='__main__': main()
