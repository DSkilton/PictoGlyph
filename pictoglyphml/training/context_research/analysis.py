from __future__ import annotations

import argparse
import csv
import html
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ..queue.configuration import QueueConfiguration
from ..queue.integrity import digest
from pictoglyphml.analysis.embedding_geometry import sample_validation, load_vectors, project, write_plot

SUCCESS = {'COMPLETED', 'EARLY_STOPPED'}
TRAINERS = {'visual', 'specialist', 'extended-visual', 'chronology-visual'}
METRICS = ('accuracy', 'balanced_accuracy', 'macro_f1', 'mrr', 'top_1', 'top_5')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def snapshot(config):
    if not config.database.is_file():
        raise ValueError('Existing queue missing')
    with sqlite3.connect(f'{config.database.as_uri()}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        db.execute('BEGIN')
        jobs = [dict(r) for r in db.execute('SELECT * FROM jobs ORDER BY priority, id')]
        for job in jobs:
            for key in ('parameters', 'approval', 'dependencies'):
                job[key] = json.loads(job[key]) if job[key] is not None else None
            events = [dict(r) for r in db.execute("SELECT * FROM events WHERE job_id=? AND status IN ('COMPLETED','EARLY_STOPPED') ORDER BY seq DESC LIMIT 1", (job['id'],))]
            job['completion'] = json.loads(events[0]['detail']) if events else None
    return jobs


def completed_run(config, job):
    identifier = job['id']
    folder = config.checkpoints / identifier
    approval, completion = job['approval'], job['completion']
    if not approval or not completion:
        raise ValueError('Missing approval or completion')
    manifest = Path(approval['manifest']).resolve(strict=True)
    if not manifest.is_relative_to(config.root) or digest(manifest) != approval['manifest_sha256']:
        raise ValueError('Frozen manifest changed')
    checkpoint = digest(folder / 'best.pt')
    if checkpoint != completion['best_checkpoint_sha256']:
        raise ValueError('Checkpoint changed')
    status = read_json(folder / 'status.json')
    settings = read_json(folder / 'configuration.json')
    if status.get('status') not in SUCCESS or status.get('test_evaluated') is not False or settings.get('release_sha256') != approval['manifest_sha256']:
        raise ValueError('Invalid result scope')
    history = read_json(folder / 'history.json')
    if not isinstance(history, list) or not history:
        raise ValueError('Missing epoch history')
    trainer = job['trainer']
    if trainer == 'visual':
        best = min(history, key=lambda r: r['val_loss'])
        result = read_json(folder / f'validation-epoch-{status["epochs_completed"]}' / 'metrics.json')
        if result['checkpoint_sha256'] != checkpoint or result['manifest_sha256'] != approval['manifest_sha256']:
            raise ValueError('Original retrieval evidence mismatch')
        metrics = {'accuracy': best['val_accuracy_supported'], 'val_loss': best['val_loss'], 'supported': best['val_supported'], 'total': best['val_total'], **{k: result.get(k) for k in ('mrr', 'top_1', 'top_5')}}
        vector_path, vector_key, expected = folder / 'validation_embeddings.npz', 'vectors', result['vectors_sha256']
        best_epoch, policy = best['epoch'], 'minimum validation loss'
        retrieval = 'full train reference; stable manifest-order ties; original audit'
    elif trainer == 'specialist':
        if status['checkpoint_sha256'] != checkpoint:
            raise ValueError('Specialist checkpoint mismatch')
        clean = status['occlusion']['0.0'] if '0.0' in status['occlusion'] else status['occlusion']['0']
        metrics = {'accuracy': clean['accuracy'], 'balanced_accuracy': clean['macro_accuracy'], 'mrr': clean['mrr'], 'top_5': clean['retrieval_top5'], 'supported': clean['supported'], 'total': clean['total']}
        vector_path, vector_key, expected = folder / 'development_embeddings.npz', 'identity', None
        best_epoch, policy = status['best_epoch'], 'maximum mean(macro accuracy, MRR)'
        retrieval = 'specialist ranking implementation; tie policy differs from original/extended'
    else:
        result = read_json(folder / 'metrics.json')
        if result['checkpoint_sha256'] != checkpoint or result['manifest_sha256'] != approval['manifest_sha256'] or result.get('test_evaluated') is not False:
            raise ValueError('Extended metric evidence mismatch')
        metrics = {k: result.get(k) for k in ('accuracy', 'balanced_accuracy', 'macro_f1', 'val_loss', 'supported', 'total', 'sound_accuracy')}
        metrics.update({k: result['retrieval'].get(k) for k in ('mrr', 'top_1', 'top_5')})
        vector_path, vector_key, expected = folder / 'development_embeddings.npz', 'vectors', result['vectors_sha256']
        best_epoch, policy = result['best_epoch'], 'minimum validation loss'
        retrieval = 'full train reference; stable manifest-order ties; chunked ranking'
    vector_sha = digest(vector_path)
    if expected and expected != vector_sha:
        raise ValueError('Saved embedding checksum mismatch')
    if metrics['supported'] != metrics['total']:
        retrieval += '; unsupported validation classes present'
    summary = {'job_id': identifier, 'trainer': trainer, 'release_sha256': approval['manifest_sha256'], 'status': status['status'], 'best_epoch': best_epoch, 'epochs_completed': len(history), 'selection_policy': policy, 'retrieval_protocol': retrieval, 'checkpoint_sha256': checkpoint, 'vectors_sha256': vector_sha, 'vector_checksum_previously_recorded': bool(expected), 'seed': settings.get('seed'), 'context_sha256': settings.get('context_sha256'), 'encoding': settings.get('encoding'), 'mode': settings.get('mode'), **metrics}
    return {'summary': summary, 'settings': settings, 'status': status, 'history': history, 'manifest': manifest, 'vector_path': vector_path, 'vector_key': vector_key, 'folder': folder}


def error_tables(run, manifest_rows):
    trainer = run['summary']['trainer']
    validation = {r['id']: r for r in manifest_rows if r['partition'] == 'validation'}
    train_counts = Counter(r['label'] for r in manifest_rows if r['partition'] == 'train')
    path = run['folder'] / 'validation_predictions.csv'
    if trainer in {'extended-visual', 'chronology-visual'} and path.is_file():
        metrics = read_json(run['folder'] / 'metrics.json')
        if digest(path) != metrics['predictions_sha256']:
            raise ValueError('Validation predictions changed')
        rows = read_rows(path)
    elif trainer == 'specialist' and run['summary']['supported'] == len(validation):
        folder = run['folder'] / 'diagnostics' / f'epoch-{run["summary"]["best_epoch"]:05d}'
        path = folder / 'misclassifications.csv'
        if not path.is_file():
            return [], [], []
        inverse = {int(v): k for k, v in run['settings']['classes'].items()}
        errors = {}
        for row in read_rows(path):
            identifier = row['id']
            if identifier not in validation or identifier in errors or inverse[int(row['expected'])] != validation[identifier]['label']:
                raise ValueError('Invalid specialist diagnostic identity')
            errors[identifier] = inverse[int(row['predicted'])]
        rows = [{'id': i, 'label': r['label'], 'predicted': errors.get(i, r['label'])} for i, r in validation.items()]
        expected = Counter((r['label'], r['predicted']) for r in rows)
        actual = {(inverse[int(r['expected'])], inverse[int(r['predicted'])]): int(r['count']) for r in read_rows(folder / 'confusion.csv')}
        if expected != actual or abs(sum(r['label'] == r['predicted'] for r in rows)/len(rows)-run['summary']['accuracy']) > 1e-6:
            raise ValueError('Specialist diagnostics do not match best checkpoint accuracy/confusion')
        run['summary']['diagnostics_sha256'] = digest(path)
        run['summary']['diagnostics_confusion_sha256'] = digest(folder / 'confusion.csv')
    else:
        return [], [], []
    if len(rows) != len(validation) or {r['id'] for r in rows} != set(validation):
        raise ValueError('Predictions must contain every validation ID exactly once')
    counts, correct, groups, group_correct, confusion = Counter(), Counter(), Counter(), Counter(), Counter()
    for row in rows:
        original = validation[row['id']]
        if original['label'] != row['label'] or row['predicted'] not in train_counts:
            raise ValueError('Prediction identity mismatch')
        label, group = row['label'], original['group']
        counts[label] += 1
        groups[group] += 1
        if label == row['predicted']:
            correct[label] += 1
            group_correct[group] += 1
        else:
            confusion[(label, row['predicted'])] += 1
    name = run['summary']['job_id']
    classes = [{'job_id': name, 'label': label, 'train_support': train_counts[label], 'validation_support': counts[label], 'correct': correct[label], 'recall': correct[label]/counts[label] if counts[label] else None} for label in sorted(train_counts)]
    documents = [{'job_id': name, 'group': g, 'validation_support': n, 'accuracy': group_correct[g]/n} for g, n in sorted(groups.items())]
    errors = [{'job_id': name, 'actual': a, 'predicted': b, 'count': n} for (a, b), n in confusion.most_common()]
    return classes, documents, errors


def paired_table(runs, manifests):
    eligible = defaultdict(list)
    for run in runs:
        if run['summary']['trainer'] in {'extended-visual','chronology-visual'}:
            eligible[run['summary']['release_sha256']].append(run)
    result = []
    for sha, cohort in eligible.items():
        predictions = {}
        for run in cohort:
            path = run['folder'] / 'validation_predictions.csv'
            if path.is_file():
                metrics = read_json(run['folder']/'metrics.json')
                if digest(path) != metrics['predictions_sha256']:
                    raise ValueError('Changed validation prediction file')
                values = read_rows(path)
                predictions[run['summary']['job_id']] = {r['id']: r['predicted'] == r['label'] for r in values}
        pairs = (('modern-geometric-control-v1','modern-geometric-v1'), ('hiragana-geometric-control-v1','hiragana-geometric-v1'), ('hiragana-missing-context-v1','hiragana-fusion-v1'), ('hiragana-shuffled-context-v1','hiragana-fusion-v1'), ('hiragana-fusion-v1','hiragana-year-fusion-v1'), ('hiragana-year-fusion-v1','hiragana-range-fusion-v1'), ('hiragana-range-missing-v1','hiragana-range-fusion-v1'), ('hiragana-range-shuffled-v1','hiragana-range-fusion-v1'))
        val = {r['id']:r for r in manifests[sha] if r['partition']=='validation'}
        for left,right in pairs:
            if left not in predictions or right not in predictions:
                continue
            a,b = predictions[left],predictions[right]
            if set(a)!=set(val) or set(b)!=set(val):
                raise ValueError('Paired run validation IDs differ')
            by_group=defaultdict(list)
            for identifier,row in val.items():
                by_group[row['group']].append(int(b[identifier])-int(a[identifier]))
            for group, diffs in sorted(by_group.items()):
                result.append({'control':left,'comparison':right,'group':group,'validation_support':len(diffs),'accuracy_delta':sum(diffs)/len(diffs),'improved_examples':sum(x>0 for x in diffs),'worsened_examples':sum(x<0 for x in diffs)})
    return result


def dashboard(output, summaries, histories, issues):
    import plotly.graph_objects as go
    from plotly.io import to_html
    esc = lambda x: html.escape('' if x is None else str(x))
    chunks = ['<!doctype html><html><meta charset="utf-8"><title>PictoGlyph experiment review</title><style>body{font:15px system-ui;margin:30px;color:#263238;background:#fff}table{border-collapse:collapse;font-size:13px}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:left}th{background:#edf0f2}h2{margin-top:28px}code{font-size:12px}.scroll{overflow:auto}</style><h1>PictoGlyph — development experiment review</h1><p>Best checkpoint metrics, grouped by frozen release. Different checkpoint selection and retrieval policies are retained; these are descriptive validation comparisons, not independent test results.</p>']
    columns = ['job_id','trainer','status','best_epoch','epochs_completed',*METRICS,'selection_policy','retrieval_protocol']
    include_js = True
    for sha in sorted({r['release_sha256'] for r in summaries}):
        cohort = [r for r in summaries if r['release_sha256']==sha]
        chunks.append(f'<h2>Release <code>{esc(sha)}</code></h2><div class="scroll"><table><thead><tr>'+''.join(f'<th>{esc(k)}</th>' for k in columns)+'</tr></thead><tbody>')
        for row in cohort:
            chunks.append('<tr>'+''.join(f'<td>{esc(round(row[k],5) if isinstance(row.get(k),float) else row.get(k))}</td>' for k in columns)+'</tr>')
        chunks.append('</tbody></table></div>')
        for metric, title in [('accuracy','Validation accuracy'),('balanced_accuracy','Balanced accuracy / macro recall'),('mrr','Mean reciprocal rank'),('train_loss','Training objective (not comparable across loss functions)')]:
            fig = go.Figure()
            for row in cohort:
                history=histories[row['job_id']]
                alias={'accuracy':'val_accuracy_supported','balanced_accuracy':'macro_accuracy'}.get(metric,metric)
                vals=[r.get(metric,r.get(alias)) for r in history]
                if any(v is not None for v in vals):
                    fig.add_scatter(x=[r['epoch'] for r in history],y=vals,name=row['job_id'],mode='lines+markers')
            if fig.data:
                fig.update_layout(title=title,xaxis_title='Epoch',yaxis_title=metric,template='plotly_white')
                chunks.append(to_html(fig,full_html=False,include_plotlyjs=include_js))
                include_js = False
    chunks.append('<h2>Evidence limitations and skipped runs</h2><ul>'+''.join(f'<li>{esc(i)}</li>' for i in issues)+'</ul><p>See CSV exports for class-level recall, confusion pairs, per-document accuracy and paired document-level differences. Missing metrics remain blank. Specialist diagnostics and vectors are hashed at report time, rather than independently pinned during training. Geometry plots are separate descriptive projections, not aligned coordinate systems.</p></html>')
    output.write_text('\n'.join(chunks),encoding='utf-8')



def export_sql(output, summaries):
    import hashlib
    literal = lambda text: "'" + str(text).replace("'", "''") + "'"
    with output.open('x', encoding='utf-8') as stream:
        stream.write('BEGIN;\nSET LOCAL standard_conforming_strings = on;\nCREATE SCHEMA IF NOT EXISTS pictoglyph_research;\nCREATE TABLE IF NOT EXISTS pictoglyph_research.experiment_comparison (job_id text NOT NULL, checkpoint_sha256 text NOT NULL, summary_sha256 text NOT NULL, release_sha256 text NOT NULL, payload jsonb NOT NULL, imported_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY(job_id,checkpoint_sha256,summary_sha256));\n')
        for row in summaries:
            payload = json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)
            sha = hashlib.sha256(payload.encode('utf-8')).hexdigest()
            values = ','.join(literal(v) for v in (row['job_id'],row['checkpoint_sha256'],sha,row['release_sha256'],payload))
            stream.write(f'INSERT INTO pictoglyph_research.experiment_comparison(job_id,checkpoint_sha256,summary_sha256,release_sha256,payload) VALUES ({values}) ON CONFLICT DO NOTHING;\n')
        stream.write('COMMIT;\n')

def report(config, output):
    jobs = snapshot(config)
    runs, issues, manifests = [], [], {}
    classes, documents, errors = [], [], []
    for job in jobs:
        if job['status'] not in SUCCESS or job['trainer'] not in TRAINERS:
            continue
        try:
            run=completed_run(config,job)
            sha=run['summary']['release_sha256']
            if sha not in manifests:
                manifests[sha]=read_rows(run['manifest'])
            a,b,c=error_tables(run,manifests[sha])
            classes.extend(a);documents.extend(b);errors.extend(c)
            runs.append(run)
            print('VERIFIED:',job['id'],flush=True)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            issues.append(f'{job["id"]}: {exc}')
            print('SKIP:',issues[-1],flush=True)
    if not runs:
        raise ValueError(f'No verified completed runs: {issues}')
    output.mkdir(parents=True,exist_ok=False)
    summaries=[r['summary'] for r in runs]
    histories={r['summary']['job_id']:r['history'] for r in runs}
    write_csv(output/'comparison.csv',summaries)
    write_csv(output/'per-class.csv',classes)
    write_csv(output/'per-document.csv',documents)
    write_csv(output/'confusion-pairs.csv',errors)
    write_csv(output/'paired-document-deltas.csv',paired_table(runs,manifests))
    write_csv(output/'queue-status.csv',[{k:r[k] for k in ('id','status','trainer','priority')} for r in jobs])
    dashboard(output/'dashboard.html',summaries,histories,issues)
    export_sql(output/'comparison.sql',summaries)
    records=[{'summary':r['summary'],'settings':r['settings'],'status':r['status'],'history':r['history']} for r in runs]
    (output/'report.json').write_text(json.dumps({'runs':records,'issues':issues,'test_evaluated':False},indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(f'Research comparison: {output}',flush=True)


def geometry(config, output, names, per_class, seed, methods):
    from threadpoolctl import threadpool_limits
    jobs={r['id']:r for r in snapshot(config)}
    runs=[]
    for name in names:
        job=jobs.get(name)
        if not job or job['status'] not in SUCCESS or job['trainer'] not in TRAINERS:
            raise ValueError(f'Experiment not successfully completed: {name}')
        runs.append(completed_run(config,job))
    if len({r['summary']['release_sha256'] for r in runs})!=1:
        raise ValueError('Geometry comparison requires identical frozen release')
    rows=read_rows(runs[0]['manifest'])
    selected=sample_validation(rows,per_class,seed)
    development={r['id'] for r in rows if r['partition'] in {'train','validation'}}
    selected_rows={r['id']:r for r in rows if r['partition']=='validation'}
    output.mkdir(parents=True,exist_ok=False)
    write_csv(output/'sample.csv',[{'id':i,'label':l,'group':selected_rows[i]['group']} for i,l in selected])
    results=[]
    with threadpool_limits(limits=2):
        for run in runs:
            name=run['summary']['job_id']
            vectors=load_vectors(run['vector_path'],run['vector_key'],selected,development)
            for method in methods:
                for dim in (2,3):
                    key=f'{name}-{method}-{dim}d'
                    print(key,flush=True)
                    try:
                        coords,details=project(vectors,method,dim,seed)
                    except ModuleNotFoundError as exc:
                        results.append({'name':key,'status':'SKIPPED','reason':str(exc)})
                        continue
                    write_plot(output/f'{key}.html',coords,selected,key+' — validation')
                    write_csv(output/f'{key}.csv',[{'id':identifier,'label':label,**dict(zip(('x','y','z'),map(float,c)))} for (identifier,label),c in zip(selected,coords)])
                    results.append({'name':key,'status':'COMPLETE',**details})
    (output/'geometry.json').write_text(json.dumps({'models':[r['summary'] for r in runs],'seed':seed,'per_class_cap':per_class,'sample_count':len(selected),'projections':results,'test_evaluated':False,'note':'Separate fitted projections are descriptive; do not compare coordinates or distances directly across models.'},indent=2,allow_nan=False))
    print(f'Historical geometry: {output}',flush=True)


def main():
    p=argparse.ArgumentParser(description='Read-only development result comparisons')
    sub=p.add_subparsers(dest='action',required=True)
    r=sub.add_parser('report');r.add_argument('--output',type=Path,required=True)
    g=sub.add_parser('geometry');g.add_argument('--output',type=Path,required=True);g.add_argument('--models',nargs='+',required=True);g.add_argument('--per-class',type=int,default=25);g.add_argument('--seed',type=int,default=17);g.add_argument('--methods',nargs='+',choices=('pca','umap','tsne'),default=('pca','umap','tsne'))
    args=p.parse_args();config=QueueConfiguration.defaults()
    if args.action=='report':report(config,args.output)
    else:geometry(config,args.output,args.models,args.per_class,args.seed,args.methods)


if __name__=='__main__':
    main()
