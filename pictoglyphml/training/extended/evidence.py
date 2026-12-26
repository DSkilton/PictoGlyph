from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from ..queue import QueueConfiguration, SQLiteJobRepository
from ..queue.integrity import digest
from ..queue.models import SUCCESS
from .data import FIELDS, read_csv, value


def export_results(config, output):
    repo=SQLiteJobRepository(config)
    records=[]
    for row in repo.list():
        if row['status'] not in SUCCESS or row['trainer'] not in {'visual','specialist','extended-visual'}:
            continue
        job=repo.show(row['id'])
        folder=config.checkpoints/row['id']
        completion=[e for e in job['events'] if e['status'] in SUCCESS][-1]
        sha=completion['detail']['best_checkpoint_sha256']
        if digest(folder/'best.pt') != sha:
            raise ValueError(f'Checkpoint changed: {row["id"]}')
        status=json.loads((folder/'status.json').read_text())
        if status.get('test_evaluated') is not False:
            raise ValueError('Unexpected test evaluation status')
        files={}
        for p in [folder/'status.json',folder/'configuration.json',folder/'history.json',folder/'metrics.json',*folder.glob('validation-epoch-*/metrics.json')]:
            if p.is_file():
                files[str(p.relative_to(folder))]={'sha256':digest(p),'content':json.loads(p.read_text())}
        records.append({'job_id':row['id'],'checkpoint_sha256':sha,'release_sha256':job['approval']['manifest_sha256'],'status':row['status'],'completion':completion,'files':files})
    if not records:
        raise ValueError('No completed training records')
    output.mkdir(parents=True,exist_ok=False)
    (output/'results.json').write_text(json.dumps(records,indent=2,ensure_ascii=False,allow_nan=False))
    def literal(v): return "'"+v.replace("'","''")+"'"
    with (output/'results.sql').open('x') as stream:
        stream.write('BEGIN;\nSET LOCAL standard_conforming_strings = on;\nCREATE SCHEMA IF NOT EXISTS pictoglyph_research;\nCREATE TABLE IF NOT EXISTS pictoglyph_research.experiment_result (job_id text NOT NULL, checkpoint_sha256 text NOT NULL, release_sha256 text NOT NULL, payload jsonb NOT NULL, imported_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY(job_id, checkpoint_sha256));\n')
        for r in records:
            values=','.join(literal(v) for v in (r['job_id'],r['checkpoint_sha256'],r['release_sha256'],json.dumps(r,ensure_ascii=False,allow_nan=False)))
            stream.write(f'INSERT INTO pictoglyph_research.experiment_result(job_id,checkpoint_sha256,release_sha256,payload) VALUES ({values}) ON CONFLICT DO NOTHING;\n')
            stream.write(f'CREATE TEMP TABLE IF NOT EXISTS result_import_guard (valid boolean NOT NULL CHECK(valid)) ON COMMIT DROP;\nINSERT INTO result_import_guard SELECT release_sha256={literal(r["release_sha256"])} AND payload={literal(json.dumps(r,ensure_ascii=False,allow_nan=False))}::jsonb FROM pictoglyph_research.experiment_result WHERE job_id={literal(r["job_id"])} AND checkpoint_sha256={literal(r["checkpoint_sha256"])};\n')
        stream.write('COMMIT;\n')
    print(f'Exported {len(records)} checksum-verified runs to {output}; PostgreSQL unchanged')


def feedback_graph(config, reviewed, source_job, output):
    repo=SQLiteJobRepository(config)
    job=repo.get(source_job)
    if job.status not in SUCCESS or job.trainer!='extended-visual':
        raise ValueError('Need a completed extended training run')
    folder=config.checkpoints/source_job
    checkpoint=digest(folder/'best.pt')
    events=repo.show(source_job)['events']
    if checkpoint != [e['detail']['best_checkpoint_sha256'] for e in events if e['status'] in SUCCESS][-1]:
        raise ValueError('Checkpoint changed')
    metrics=json.loads((folder/'metrics.json').read_text())
    if digest(folder/'training-review.csv') != metrics['training_review_sha256'] or digest(job.approval['manifest']) != job.approval['manifest_sha256']:
        raise ValueError('Candidate file or release changed')
    candidates={r['id']:r for r in read_csv(folder/'training-review.csv')}
    training={r['id']:r for r in read_csv(job.approval['manifest']) if r['partition']=='train'}
    reviews=read_csv(reviewed)
    if not reviews or len({r['id'] for r in reviews})!=len(reviews):
        raise ValueError('Require distinct reviewed candidates')
    confirmed=[]
    edges=[]
    for r in reviews:
        original=candidates.get(r['id']); train=training.get(r['id'])
        if not original or not train or any(r[k]!=original[k] or r[k]!=train[k] for k in ('sha256','label')):
            raise ValueError('Review must match training candidate and frozen label')
        if not r['reviewer'].strip() or not r['evidence'].strip() or r['decision'] not in {'confirm_label','ambiguous','segmentation_issue','correct_label'}:
            raise ValueError('Review decision and evidence required')
        corrected = r.get('corrected_label','').strip()
        if (r['decision']=='correct_label') != bool(corrected):
            raise ValueError('Correction requires a proposed corrected label; other decisions must leave it blank')
        if r['decision']=='confirm_label': confirmed.append(r)
        edges.append((source_job,r['id'],r['sha256'],checkpoint,r['decision'],r['reviewer'],r['evidence'],corrected))
    output.mkdir(parents=True,exist_ok=False)
    with sqlite3.connect(output/'feedback.sqlite3') as db:
        db.execute('CREATE TABLE review(run_id TEXT, sample_id TEXT, crop_sha256 TEXT, checkpoint_sha256 TEXT, decision TEXT, reviewer TEXT, evidence TEXT, corrected_label TEXT, PRIMARY KEY(run_id,sample_id))')
        db.executemany('INSERT INTO review VALUES(?,?,?,?,?,?,?,?)',edges)
        db.execute("CREATE VIEW graph_edges AS SELECT 'run:'||run_id AS source,'reviewed_training_sample' AS relation,'sample:'||sample_id AS target FROM review UNION ALL SELECT 'sample:'||sample_id,'review_decision','decision:'||decision FROM review")
    import csv
    with (output/'confirmed-feedback.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['id','sha256','label','decision','reviewer','evidence'],extrasaction='ignore'); writer.writeheader(); writer.writerows(confirmed)
    print(f'Recorded {len(reviews)} reviews; {len(confirmed)} confirmed for sampling; no original labels modified')


def manuscript_context(config, output, reviewed=None):
    import csv
    repo=SQLiteJobRepository(config)
    job=repo.get('ancient-cnn')
    if job.status not in SUCCESS or not job.approval:
        raise ValueError('Historical baseline must be complete')
    manifest=Path(job.approval['manifest'])
    if digest(manifest)!=job.approval['manifest_sha256']:
        raise ValueError('Historical manifest changed')
    rows=[r for r in read_csv(manifest) if r['partition']!='test']
    groups={r['group']:r['partition'] for r in rows}
    output.parent.mkdir(parents=True,exist_ok=True)
    if reviewed is None:
        with output.open('x',newline='',encoding='utf-8') as stream:
            w=csv.DictWriter(stream,fieldnames=['group','partition',*FIELDS,'reviewer','evidence']);w.writeheader()
            w.writerows({'group':g,'partition':p} for g,p in sorted(groups.items()))
        print(f'Created {len(groups)} development manuscript review rows. Leave unknown values blank.')
        return
    known={}
    for r in read_csv(reviewed):
        if r['group'] not in groups or r['partition']!=groups[r['group']] or r['group'] in known:
            raise ValueError('Unknown, duplicate or held-out manuscript')
        if any(value(r,f) for f in FIELDS):
            if not value(r,'reviewer') or not value(r,'evidence'):
                raise ValueError('Reviewed context requires evidence')
            known[r['group']]=r
    if not known:
        raise ValueError('No reviewed contextual values')
    with output.open('x',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=['id','sha256',*FIELDS,'reviewer','evidence']);w.writeheader()
        for r in rows:
            context=known.get(r['group'])
            if context:
                w.writerow({'id':r['id'],'sha256':r['sha256'],**{f:context.get(f,'') for f in (*FIELDS,'reviewer','evidence')}})
    print(f'Expanded reviewed context from {len(known)} manuscripts; no test records used')


def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='action',required=True)
    exp=sub.add_parser('export-results'); exp.add_argument('--output',type=Path,required=True)
    graph=sub.add_parser('feedback-graph'); graph.add_argument('--reviewed',type=Path,required=True); graph.add_argument('--source-job',required=True); graph.add_argument('--output',type=Path,required=True)
    context=sub.add_parser('context-template'); context.add_argument('--output',type=Path,required=True)
    expand=sub.add_parser('expand-context'); expand.add_argument('--reviewed',type=Path,required=True); expand.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); config=QueueConfiguration.defaults()
    if not config.database.is_file(): raise ValueError('Queue missing')
    if args.action=='export-results': export_results(config,args.output)
    elif args.action=='feedback-graph': feedback_graph(config,args.reviewed,args.source_job,args.output)
    elif args.action=='context-template': manuscript_context(config,args.output)
    else: manuscript_context(config,args.output,args.reviewed)


if __name__=='__main__': main()
