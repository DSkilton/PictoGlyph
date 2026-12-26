"""Persist completed, immutable evidence and learned vectors in the existing PostgreSQL database."""
import argparse, csv, hashlib, json, os
from pathlib import Path
import numpy as np
from .research_story import sha


def publish(folder,dsn,cohort=None):
    import psycopg
    from psycopg.types.json import Jsonb
    root=Path(folder).resolve();summary=json.loads((root/'summary.json').read_text());files=sorted(p for p in root.rglob('*') if p.is_file() and not p.is_symlink());manifest={str(p.relative_to(root)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in files};run_id=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    if any(p.stat().st_size>256*1024**2 for p in files):raise ValueError('Artifact exceeds 256 MiB; chunking required before publish')
    lookup={}
    if cohort:
        with Path(cohort).open(newline='',encoding='utf-8-sig') as f:lookup={r['observation_id']:r for r in csv.DictReader(f)}
        if summary.get('cohort_sha256')!=sha(cohort):raise ValueError('Cohort hash mismatch')
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute('SELECT 1 FROM public.pg_research_run WHERE run_sha256=%s',(run_id,))
            if cur.fetchone():return run_id
            cur.execute('INSERT INTO public.pg_research_run(run_sha256,run_kind,summary,manifest) VALUES (%s,%s,%s,%s)',(run_id,summary.get('status','UNKNOWN'),Jsonb(summary),Jsonb(manifest)))
            for p in files:
                rel=str(p.relative_to(root));data=p.read_bytes();digest=hashlib.sha256(data).hexdigest()
                if digest!=manifest[rel]['sha256']:raise ValueError('Artifact changed during publish')
                cur.execute('INSERT INTO public.pg_research_artifact VALUES (%s,%s,%s,%s,%s)',(run_id,rel,digest,len(data),data))
                if lookup and p.suffix=='.npz':
                    with np.load(p,allow_pickle=False) as d:
                        if not {'observation_ids','embedding','partition'}<=set(d.files):continue
                        vec=d['embedding'];ids=d['observation_ids'].astype(str);parts=d['partition'].astype(str)
                        if len(set(ids))!=len(ids) or set(ids)!=set(lookup) or len(vec)!=len(ids) or len(parts)!=len(ids) or not np.isfinite(vec).all():raise ValueError('Vector membership or value mismatch')
                        with cur.copy('COPY public.pg_research_learned_vector (run_sha256,arm_seed,observation_id,revision,partition,dimension,vector) FROM STDIN') as cp:
                            for oid,part,v in zip(ids,parts,vec):
                                r=lookup[oid]
                                if part!=r['partition']:raise ValueError('Partition mismatch')
                                cp.write_row((run_id,p.stem,int(oid),int(r['revision']),part,len(v),v.tolist()))
    return run_id

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--cohort',type=Path);a=p.parse_args();print(publish(a.folder,os.environ['PICTOGLYPH_RESEARCH_DSN'],a.cohort))
