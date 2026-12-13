"""Read frozen MMM ranks; produce descriptive paired error analysis without inference."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

METRICS = ('top_1', 'top_5', 'top_10', 'mrr', 'macro_top_1')
MISSING = {'', 'unknown', 'unc', 'none', 'null', 'n/a'}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows, fields=None):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0] if rows else []))
        writer.writeheader(); writer.writerows(rows)


def label(row):
    return 'Egyptian hieroglyphs::'+row['gardiner_label']


def bucket(n):
    return '0' if n == 0 else '1–4' if n < 5 else '5–19' if n < 20 else '20–99' if n < 100 else '100+'


def known(value):
    return str(value or '').strip().lower() not in MISSING


def metrics(ranks, labels):
    ranks = np.asarray(ranks, dtype=int)
    labels = np.asarray(labels)
    if not len(ranks) or len(ranks) != len(labels) or np.any(ranks < 0):
        raise ValueError('Invalid ranks or labels')
    correct = ranks == 1
    return {'top_1': float(correct.mean()), 'top_5': float(((ranks > 0)&(ranks <= 5)).mean()), 'top_10': float(((ranks > 0)&(ranks <= 10)).mean()), 'mrr': float(np.mean(1/np.where(ranks > 0, ranks, np.inf))), 'macro_top_1': float(np.mean([correct[labels == k].mean() for k in sorted(set(labels))]))}


def check_metrics(actual, expected):
    for key in METRICS:
        if not np.isclose(actual[key], float(expected[key]), atol=1e-9, rtol=0):
            raise ValueError(f'Rank-derived {key} differs: {actual[key]} vs {expected[key]}')


def load_frozen(cache, final, freeze):
    cache, final, freeze = Path(cache), Path(final), Path(freeze)
    summary, spec = read_json(final/'summary.json'), read_json(freeze)
    if summary['status'] != 'FROZEN_RESERVED_MMM_EVALUATION' or spec['status'] != 'FROZEN_MMM_EVALUATION_PROTOCOL':
        raise ValueError('Expected frozen MMM evaluation')
    if summary['freeze_sha256'] != sha(freeze) or spec['split_sha256'] != sha(cache/'split.csv') or spec['embedding_profile_sha256'] != sha(cache/'embedding_profile.json'):
        raise ValueError('Freeze, split or embedding profile hash mismatch')
    rows = [r for r in read_csv(cache/'split.csv') if r['benchmark_status'] == 'ELIGIBLE']
    if any(r['partition'] not in ('reference','validation','test') for r in rows):
        raise ValueError('Unknown partition')
    if len({r['sha256'] for r in rows}) != len(rows):
        raise ValueError('Repeated eligible checksum')
    for field in ('source_document','document_component'):
        groups = defaultdict(set)
        for r in rows:
            if not r[field]: raise ValueError(f'Missing {field}')
            groups[r[field]].add(r['partition'])
        if any(len(v)>1 for v in groups.values()): raise ValueError(f'Cross-partition {field}')
    test = sorted((r for r in rows if r['partition']=='test'), key=lambda r:r['sha256'])
    if len(test)!=summary['reserved_queries'] or len(test)!=spec['reserved_queries'] or len({r['document_component'] for r in test})!=spec['reserved_source_components']:
        raise ValueError('Reserved cohort mismatch')
    if Counter(r['partition'] for r in rows)!=Counter(reference=spec['reference'],validation=spec['validation'],test=spec['reserved_queries']):
        raise ValueError('Partition count mismatch')
    refs = Counter(label(r) for r in rows if r['partition']=='reference')
    if set(refs)!=set(spec['classes']): raise ValueError('Class vocabulary mismatch')
    labels = [label(r) for r in test]; seeds = spec['seeds']; arrays={}; predictions={}
    for seed in seeds:
        for modality in ('visual','fused'):
            rank_file=final/f'seed-{seed}-{modality}-ranks.csv'; ranked=read_csv(rank_file)
            lookup={r['sha256']:r for r in ranked}
            if len(lookup)!=len(ranked) or set(lookup)!={r['sha256'] for r in test}: raise ValueError('Rank identity mismatch')
            ordered=[lookup[r['sha256']] for r in test]
            if any(a['source_label']!=label(b) or a['document_component']!=b['document_component'] or a['predicted'] not in refs for a,b in zip(ordered,test)): raise ValueError('Rank label or component mismatch')
            ranks=np.asarray([int(r['rank']) for r in ordered]); supported=np.asarray([v in refs for v in labels])
            if np.any((ranks==0)!=~supported) or np.any(ranks>len(refs)) or np.any(ranks<0): raise ValueError('Invalid supported rank')
            check_metrics(metrics(ranks,labels),summary['per_seed'][str(seed)][modality])
            arrays[seed,modality]=ranks; predictions[seed,modality]=[r['predicted'] for r in ordered]
    for modality in ('visual','fused'):
        values=[metrics(arrays[s,modality],labels) for s in seeds]
        check_metrics({k:float(np.mean([v[k] for v in values])) for k in METRICS},summary['mean_across_seeds'][modality])
    return rows,test,refs,seeds,arrays,predictions


def analyse(cache, final, freeze, output, bootstrap=2000):
    rows,test,refs,seeds,arrays,predictions=load_frozen(cache,final,freeze)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    labels=np.array([label(r) for r in test]); groups=defaultdict(list)
    for i,r in enumerate(test):
        for dim,value in [('all','all'),('symbol',labels[i]),('frequency',bucket(refs[labels[i]])),('style',r['style'] if known(r.get('style')) else '(missing)'),('source_document',r['source_document']),('document_component',r['document_component'])]:groups[dim,value].append(i)
    out=[]
    for (dim,value),ids in sorted(groups.items()):
        sub={m:{k:float(np.mean([metrics(arrays[s,m][ids],labels[ids])[k] for s in seeds])) for k in METRICS} for m in ('visual','fused')}
        out.append(dict(dimension=dim,value=value,queries=len(ids),classes=len(set(labels[ids])),components=len({test[i]['document_component'] for i in ids}),**{f'{m}_{k}':v for m,vals in sub.items() for k,v in vals.items()},**{f'delta_{k}':sub['fused'][k]-sub['visual'][k] for k in METRICS}))
    write_csv(output/'subgroups.csv',out)
    errors=Counter(); transitions=[]
    for s in seeds:
        for i,r in enumerate(test):
            v,f=arrays[s,'visual'][i],arrays[s,'fused'][i]
            transitions.append(dict(seed=s,sha256=r['sha256'],symbol=labels[i],style=r.get('style',''),source_document=r['source_document'],document_component=r['document_component'],reference_frequency=refs[labels[i]],visual_rank=int(v),fused_rank=int(f),visual_predicted=predictions[s,'visual'][i],fused_predicted=predictions[s,'fused'][i]))
            for m,rank in [('visual',v),('fused',f)]:
                if rank!=1:errors[m,labels[i],predictions[s,m][i]]+=1
    write_csv(output/'paired_queries.csv',transitions)
    write_csv(output/'confusions.csv',[dict(modality=m,true_symbol=a,predicted_symbol=b,seed_query_errors=n) for (m,a,b),n in errors.most_common()],['modality','true_symbol','predicted_symbol','seed_query_errors'])
    components=sorted({r['document_component'] for r in test}); ids=[np.array([i for i,r in enumerate(test) if r['document_component']==g]) for g in components]
    intervals=[]; rng=np.random.default_rng(2026)
    if bootstrap>0 and len(ids)>1:
        sampled=rng.integers(0,len(ids),size=(bootstrap,len(ids))); sizes=np.array([len(i) for i in ids]); denom=sizes[sampled].sum(1)
        for key,transform in [('top_1',lambda x:(x==1).astype(float)),('mrr',lambda x:1/np.where(x>0,x,np.inf))]:
            delta=np.mean([transform(arrays[s,'fused'])-transform(arrays[s,'visual']) for s in seeds],axis=0); sums=np.array([delta[i].sum() for i in ids]); dist=sums[sampled].sum(1)/denom
            intervals.append(dict(metric=key,delta=float(delta.mean()),lower=float(np.quantile(dist,.025)),upper=float(np.quantile(dist,.975)),components=len(ids),resamples=bootstrap))
    write_csv(output/'paired_component_bootstrap.csv',intervals,['metric','delta','lower','upper','components','resamples'])
    distribution=[]; coverage=[]
    for part in ('reference','validation','test'):
        subset=[r for r in rows if r['partition']==part]
        for dim,fn in [('symbol',label),('style',lambda r:r.get('style','') if known(r.get('style')) else '(missing)'),('frequency',lambda r:bucket(refs[label(r)]))]:
            for value,count in sorted(Counter(fn(r) for r in subset).items()):distribution.append(dict(partition=part,dimension=dim,value=value,count=count))
        for field in ('style','material','region','period','culture','date_from','date_to','artefact_id','inscription_id'):
            coverage.append(dict(partition=part,field=field,records=len(subset),recorded=sum(known(r.get(field)) for r in subset),field_exists=any(field in r for r in subset)))
    write_csv(output/'partition_distribution.csv',distribution);write_csv(output/'metadata_presence.csv',coverage)
    result={'status':'POST_HOC_FROZEN_RESULTS_ANALYSIS','queries':len(test),'seeds':seeds,'components':len(components),'freeze_sha256':sha(freeze),'split_sha256':sha(Path(cache)/'split.csv'),'rank_sha256':{f'seed-{s}-{m}-ranks.csv':sha(Path(final)/f'seed-{s}-{m}-ranks.csv') for s in seeds for m in ('visual','fused')},'notes':['No training, model selection or new retrieval scoring.','Seeds share queries. Paired component bootstrap averages seeds before resampling; few components, exploratory conditional intervals, not independent test repetitions.','Rank zero counts as a miss. Top candidate can differ from conservative rank under ties.','Metadata presence is not verification. Source style may be confounded with source document.']}
    write_json(output/'summary.json',result);return result
