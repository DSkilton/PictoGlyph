from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from pictoglyphml.evaluation.hierarchical_pooling import PrototypeBank, class_ranks, unit
from pictoglyphml.evaluation.extension.core import digest, manifest, metrics, output_directory, write_csv, write_json

MODEL = 'google/siglip2-base-patch16-naflex'
REVISION = 'b53b807d3a2d5e2b3911292f2d69e5341cdc064c'
ENCODER_SHA = '361eb4319140d92632260110e6bbbb7790a31e6239dcdfce6cc5261782675cf5'
DIMENSION = 768
SQL_BATCH = 500
QUERY_BATCH = 128


def load_store(path, wanted, found):
    with sqlite3.connect(Path(path).resolve(strict=True).as_uri()+'?mode=ro', uri=True) as db:
        db.execute('BEGIN')
        protocol = json.loads(db.execute('SELECT value FROM config WHERE id=1').fetchone()[0])
        profile = protocol['profile']
        if (profile.get('model'),profile.get('revision'),profile.get('encoder_sha256')) != (MODEL,REVISION,ENCODER_SHA):
            raise ValueError(f'Unexpected encoder protocol: {path}')
        count = 0
        keys = sorted(wanted)
        for start in range(0,len(keys),SQL_BATCH):
            batch = keys[start:start+SQL_BATCH]
            for sha,raw,blob in db.execute('SELECT sha,metadata,vector FROM records WHERE sha IN ('+','.join('?' for _ in batch)+')',batch):
                meta = json.loads(raw)
                if meta.get('image_sha256') != sha:
                    raise ValueError('Image identity mismatch in stored vector')
                vector = np.frombuffer(blob,dtype='<f4').copy()
                if vector.shape != (DIMENSION,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector),1,atol=1e-4):
                    raise ValueError('Invalid stored vector')
                if sha in found and not np.array_equal(found[sha],vector):
                    raise ValueError('Conflicting embeddings for identical bytes')
                found[sha] = vector
                count += 1
    return {'path':str(path),'profile':profile,'matching_records':count}


def rank_vectors(ref, qry, reference, query):
    labels = {v:i for i,v in enumerate(sorted({r['label'] for r in reference}))}
    bank = PrototypeBank(ref,torch.tensor([labels[r['label']] for r in reference]),[r['group'] for r in reference],{})
    targets = torch.tensor([labels.get(r['label'],-1) for r in query])
    result = []
    for start in range(0,len(qry),QUERY_BATCH):
        end = start+QUERY_BATCH
        ranks,_ = class_ranks(bank.max_scores(unit(qry[start:end]),bank.vectors,bank.labels),targets[start:end])
        result.extend(ranks.tolist())
    return result


def run(args):
    from pictoglyphml.evaluation.common_retrieval import prepare_vectors
    from pictoglyphml.training.context_research.analysis import completed_run, snapshot, SUCCESS, TRAINERS
    from pictoglyphml.training.queue.configuration import QueueConfiguration
    path, rows = manifest(args.root)
    wanted = {r['sha256'] for r in rows}
    if len(wanted)!=len(rows):
        raise ValueError('Duplicate development image hashes')
    found, stores = {}, []
    for source in args.stores:
        sha = digest(source)
        evidence = load_store(source,wanted,found)
        if digest(source)!=sha:
            raise ValueError('Vector store changed during read')
        stores.append({**evidence,'sha256':sha})
        print(f'{source}: {len(found):,} distinct matched vectors so far',flush=True)
    profiles = {json.dumps(s['profile'],sort_keys=True) for s in stores if s['matching_records']}
    if len(profiles)>1:
        raise ValueError('Matched vectors have different full inference profiles; compare profiles separately')
    reference = [r for r in rows if r['partition']=='train' and r['sha256'] in found]
    query = [r for r in rows if r['partition']=='validation' and r['sha256'] in found]
    coverage = [{'partition':p,'available':sum(r['partition']==p and r['sha256'] in found for r in rows),'total':sum(r['partition']==p for r in rows)} for p in ('train','validation')]
    output_directory(args.output)
    write_csv(args.output/'coverage.csv',coverage)
    by_group = Counter((r['partition'],r['group'],r['sha256'] in found) for r in rows)
    by_label = Counter((r['partition'],r['label'],r['sha256'] in found) for r in rows)
    for name,counts in [('group',by_group),('label',by_label)]:
        write_csv(args.output/f'coverage-by-{name}.csv',[{'partition':p,name:g,'matched':counts[p,g,True],'total':counts[p,g,True]+counts[p,g,False]} for p,g in sorted({(p,g) for p,g,_ in counts})])
    if not reference or not query:
        write_json(args.output/'report.json',{'status':'BLOCKED_NO_MATCHED_COHORT','stores':stores,'coverage':coverage,'test_evaluated':False})
        raise ValueError('No matched training/validation cohort; inspect coverage.csv; no new inference performed')
    refs,qrys = [torch.from_numpy(np.stack([found[r['sha256']] for r in selected])) for selected in (reference,query)]
    del found
    config = QueueConfiguration(root=args.root,repository=Path.cwd())
    jobs = {j['id']:j for j in snapshot(config)}
    summary,details,sources = [],[],{str(path):digest(path)}
    torch.set_num_threads(args.threads)
    with torch.inference_mode(),threadpool_limits(limits=args.threads):
        def collect(name,ref,qry):
            ranks = rank_vectors(ref,qry,reference,query)
            row = {'job_id':name,'reference_count':len(reference),**metrics(ranks,query)}
            summary.append(row)
            details.extend({'job_id':name,'id':r['id'],'label':r['label'],'group':r['group'],'rank':rank} for r,rank in zip(query,ranks))
            print(row,flush=True)
        collect('siglip2-frozen',refs,qrys)
        del refs,qrys
        for name in args.models:
            job=jobs[name]
            if job['status'] not in SUCCESS or job['trainer'] not in TRAINERS:
                raise ValueError(f'Incomplete model: {name}')
            item=completed_run(config,job)
            if item['summary']['release_sha256']!=digest(path):
                raise ValueError('Release mismatch')
            sources[str(item['vector_path'])]=digest(item['vector_path'])
            r,q,rv,qv,_,_=prepare_vectors(item,rows)
            ri,qi = ({row['id']:i for i,row in enumerate(s)} for s in (r,q))
            collect(name,rv[[ri[row['id']] for row in reference]],qv[[qi[row['id']] for row in query]])
    if any(digest(p)!=h for p,h in sources.items()):
        raise ValueError('Input changed')
    write_csv(args.output/'comparison.csv',summary)
    write_csv(args.output/'ranks.csv',details)
    write_json(args.output/'report.json',{'status':'COMPLETE','coverage':coverage,'stores':stores,'source_hashes':sources,'test_evaluated':False,'protocol':'Exact image-byte matched intersection, identical reference and query IDs for every model, class-level cosine ranking, unsupported queries counted as incorrect. Missing coverage may bias comparison. No encoder downloads or inference. Pretraining contamination unknown.'})
    print(f'Matched SigLIP2 comparison: {args.output}',flush=True)


def main():
    p=argparse.ArgumentParser()
    for name in ('root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--stores',type=Path,nargs='+',required=True)
    p.add_argument('--models',nargs='+',required=True)
    p.add_argument('--threads',type=int,default=6)
    a=p.parse_args()
    if a.threads<1 or len(set(a.models))!=len(a.models):
        p.error('Positive threads and unique models required')
    run(a)


if __name__=='__main__':
    main()
