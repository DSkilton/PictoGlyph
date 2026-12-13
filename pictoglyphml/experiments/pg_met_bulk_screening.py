"""Resumable, development-only screening of previously downloaded MET photographs."""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from . import pg_met_screening as screening
from . import pg_met_localisation as localisation
from . import pg_research_common as common

FIELDS = ['object_id', 'department', 'local_image_path', 'image_sha256', 'catalogue_hint', 'catalogue_public_domain', 'writing_cosine', 'no_writing_cosine', 'screening_margin', 'above_development_threshold', 'status', 'reason']


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    common.write_json(temp, value)
    temp.replace(path)


def inputs(batch, local, validation):
    summary, development = localisation.load_batch(batch)
    vs, reserved = localisation.load_batch(validation)
    ls = read_json(local / 'summary.json')
    threshold_path = local / 'screening_threshold.json'
    threshold = read_json(threshold_path)
    if common.sha(threshold_path) != ls['threshold_sha256'] or vs['frozen_threshold_sha256'] != ls['threshold_sha256']:
        raise ValueError('Threshold fingerprint mismatch')
    if threshold['development_queue_sha256'] != summary['queue_sha256'] or vs['development_queue_sha256'] != summary['queue_sha256'] or threshold['development_review_sha256'] != ls['screening_review_sha256']:
        raise ValueError('Development provenance mismatch')
    if not localisation.comparable_profile(summary['profile'], vs['profile']) or not localisation.comparable_profile(summary['profile'], threshold['profile']):
        raise ValueError('Incompatible screening profiles')
    objects = {r['object_id'] for r in development + reserved}
    hashes = {r['image_sha256'] for r in development + reserved}
    if set(threshold['development_objects']) != {r['object_id'] for r in development} or set(threshold['development_image_hashes']) != {r['image_sha256'] for r in development}:
        raise ValueError('Development membership mismatch')
    if {r['object_id'] for r in development} & {r['object_id'] for r in reserved} or {r['image_sha256'] for r in development} & {r['image_sha256'] for r in reserved}:
        raise ValueError('Development and validation overlap')
    root = Path(summary['dataset_root']).resolve(strict=True)
    if Path(vs['dataset_root']).resolve(strict=True) != root:
        raise ValueError('Dataset roots differ')
    index = batch / 'evidence_index.jsonl'
    if common.sha(index) != summary['index_sha256']:
        raise ValueError('Evidence index changed')
    with index.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    paths = [r['local_image_path'] for r in rows]
    if len(paths) != summary['indexed_images'] or len(set(paths)) != len(paths):
        raise ValueError('Index membership mismatch')
    for r in rows:
        p = Path(r['local_image_path'])
        if p.is_absolute() or '..' in p.parts or p.parts[:2] != ('met-pilot','images') or 'test' in {x.casefold() for x in p.parts}:
            raise ValueError('Unsafe or reserved path')
    value = float(threshold['threshold'])
    if not math.isfinite(value):
        raise ValueError('Invalid threshold')
    selected = sorted((r for r in rows if r['object_id'] not in objects), key=lambda r: (not r['catalogue_hint'], int(r['object_id']), r['local_image_path']))
    return root, selected, hashes, value, summary, vs, ls, len(rows)-len(selected)


def validated_scores(values, count):
    arr = np.asarray(values, dtype=float)
    width = sum(map(len, screening.PROMPTS.values()))
    if arr.shape != (count, width) or not np.isfinite(arr).all() or np.any(np.abs(arr) > 1.0001):
        raise ValueError('Invalid model scores')
    return arr


def run(batch, local, validation, output, encoder, limit=1000, batch_size=8):
    batch, local, validation = (Path(p).resolve(strict=True) for p in (batch, local, validation))
    root, rows, hashes, threshold, summary, vs, ls, excluded = inputs(batch, local, validation)
    output = Path(output).resolve()
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (root, batch, local, validation)) or limit < 0 or batch_size < 1:
        raise ValueError('Unsafe output or invalid limits')
    profile = {**encoder.profile, 'batch_size': batch_size}
    if not localisation.comparable_profile(summary['profile'], profile):
        raise ValueError('Use original model, runtime and batch size; do not change the frozen scoring profile')
    protocol = {'index_sha256': summary['index_sha256'], 'development_queue_sha256': summary['queue_sha256'], 'validation_queue_sha256': vs['queue_sha256'], 'threshold_sha256': ls['threshold_sha256'], 'threshold': threshold, 'dataset_root': str(root), 'profile': profile, 'implementation_sha256': common.sha(__file__), 'verification_sha256': common.sha(screening.__file__), 'association_sha256': common.sha(screening.met.__file__), 'localisation_sha256': common.sha(localisation.__file__)}
    output.mkdir(parents=True, exist_ok=True)
    dbpath = output / 'progress.sqlite'
    if not dbpath.exists() and any(output.iterdir()):
        raise ValueError('Choose an empty output directory or an existing bulk run')
    n = len(screening.PROMPTS['writing'])
    target = rows[:limit] if limit else rows
    with closing(sqlite3.connect(dbpath, timeout=1)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS protocol (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS results (path TEXT PRIMARY KEY, row_json TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS scores (sha TEXT PRIMARY KEY, value TEXT NOT NULL)')
        db.commit()
        db.execute('BEGIN IMMEDIATE')
        existing = db.execute('SELECT value FROM protocol WHERE id=1').fetchone()
        encoded = json.dumps(protocol, sort_keys=True, allow_nan=False)
        if existing and existing[0] != encoded:
            raise ValueError('Cannot resume with changed input or model protocol')
        if not existing:
            db.execute('INSERT INTO protocol VALUES (1,?)', (encoded,))
        db.commit()
        done = {p for p, in db.execute('SELECT path FROM results')}
        remaining = [r for r in target if r['local_image_path'] not in done]
        for start in range(0, len(remaining), batch_size):
            db.execute('BEGIN IMMEDIATE')
            ready, pending, records = [], {}, []
            for row in remaining[start:start+batch_size]:
                path = row['local_image_path']
                if db.execute('SELECT 1 FROM results WHERE path=?', (path,)).fetchone():
                    continue
                record = {k: row[k] for k in ('object_id','department','local_image_path','catalogue_hint','catalogue_public_domain')}
                try:
                    sha, image = screening.verify_image(root, row)
                    record['image_sha256'] = sha
                    if sha in hashes:
                        records.append({**record,'status':'EXCLUDED_COHORT_HASH','reason':'Exact image match to development or validation'})
                        continue
                    cached = db.execute('SELECT value FROM scores WHERE sha=?',(sha,)).fetchone()
                    if cached is not None:
                        ready.append((record, validated_scores([json.loads(cached[0])], 1)[0]))
                    else:
                        if sha not in pending:
                            pending[sha] = [image, []]
                        pending[sha][1].append(record)
                except (OSError, ValueError, Image.DecompressionBombError, IndexError) as exc:
                    records.append({**record,'status':'IMAGE_ISSUE','reason':str(exc)})
            if pending:
                values = validated_scores(encoder([x[0] for x in pending.values()]), len(pending))
                for (sha, (_, group)), score in zip(pending.items(), values):
                    db.execute('INSERT INTO scores VALUES (?,?)',(sha,json.dumps(score.tolist())))
                    ready.extend((r,score) for r in group)
            for record, score in ready:
                writing, other = float(score[:n].mean()), float(score[n:].mean())
                margin = writing-other
                records.append({**record,'writing_cosine':writing,'no_writing_cosine':other,'screening_margin':margin,'above_development_threshold':margin>=threshold,'status':'SCORED','reason':''})
            for record in records:
                db.execute('INSERT INTO results VALUES (?,?)',(record['local_image_path'],json.dumps(record,allow_nan=False)))
            db.commit()
            if start % (batch_size*20) == 0 or start+batch_size>=len(remaining):
                print(f'New paths attempted: {min(start+batch_size,len(remaining))}/{len(remaining)}',flush=True)
        results = [json.loads(v) for v, in db.execute('SELECT row_json FROM results')]
    results.sort(key=lambda r:(r['status']!='SCORED',-r.get('screening_margin',0),r['local_image_path']))
    counts = Counter(r['status'] for r in results)
    scored = [r for r in results if r['status']=='SCORED']
    positive = [r for r in scored if r['above_development_threshold']]
    tmp = output/'screening_scores.csv.tmp'
    screening.write_csv(tmp,FIELDS,results)
    tmp.replace(output/'screening_scores.csv')
    result = {'status':'BULK_DEVELOPMENT_SCREENING_ONLY','training_approved':False,'indexed_images':summary['indexed_images'],'excluded_cohort_object_images':excluded,'eligible_paths':len(rows),'target_paths':len(target),'attempted_total':len(results),'status_counts':dict(counts),'scored_images':len(scored),'scored_objects':len({r['object_id'] for r in scored}),'above_development_threshold_images':len(positive),'above_development_threshold_objects':len({r['object_id'] for r in positive}),'scored_by_department':dict(Counter(r['department'] for r in scored)),'above_threshold_by_department':dict(Counter(r['department'] for r in positive)),'protocol':protocol,'scores_sha256':common.sha(output/'screening_scores.csv'),'notes':['Provisional writing scores only; threshold not independently validated until separate review is evaluated.','No training, automatic labels, identity retrieval, database import or segmentation.','Cohort object IDs and exact hashes excluded; near duplicates not ruled out.','Completed paths are checkpointed snapshots; changed source files are not reverified on resume. IMAGE_ISSUE rows are retained, not automatically retried.','Limit is cumulative deterministic path prefix; zero means all eligible paths. Multiple photographs per object allowed.']}
    atomic_json(output/'summary.json',result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('batch','localisation','validation','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--limit',type=int,default=1000)
    parser.add_argument('--batch-size',type=int,default=8)
    a=parser.parse_args()
    print(json.dumps(run(a.batch,a.localisation,a.validation,a.output,screening.SiglipScreenEncoder(a.device),a.limit,a.batch_size),indent=2))


if __name__=='__main__':
    main()
