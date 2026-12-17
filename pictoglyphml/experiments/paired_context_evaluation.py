"""Read-only development comparison of matched original/crop vectors and contextual features."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np

FIELDS = ('style', 'material', 'region', 'period', 'site')
MISSING = {'', '-', '?', 'unknown', 'uncertain', 'n/a', 'none', 'null', 'not recorded'}


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def value(row, field):
    vals = {str(a['value']).strip().casefold() for a in row['metadata_assertions'] if a.get('field') == field and a.get('status') in ('VERIFIED', 'SOURCE_RECORDED') and a.get('scope') in ('SOURCE_RECORD', 'OBSERVATION') and isinstance(a.get('value'), (str, int, float))}
    vals -= MISSING
    return next(iter(vals)) if len(vals) == 1 else None


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all() or np.any(np.linalg.norm(x, axis=1) == 0):
        raise ValueError('Expected finite nonzero matrix')
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def ranks_for(q, ref, labels, groups, query, references, ids):
    scores = ref @ q
    order = sorted(range(len(references)), key=lambda j: (-scores[j], str(ids[references[j]])))
    return next((k + 1 for k, j in enumerate(order) if labels[references[j]] == labels[query]), None)


def metrics(ranks, labels):
    a = np.asarray([np.inf if x is None else x for x in ranks])
    supported = np.isfinite(a)
    return {'queries':len(a), 'supported':int(supported.sum()), 'top1':float(np.mean(a <= 1)), 'top5':float(np.mean(a <= 5)), 'top10':float(np.mean(a <= 10)), 'mrr':float(np.mean(1/a)), 'macro_top1':float(np.mean([np.mean(a[np.asarray(labels)==c]<=1) for c in sorted(set(labels))]))}


def evaluate(rows, original, crop, weight=.25):
    if not 0 < weight < 1 or len(rows) != len(original) or len(rows) != len(crop):
        raise ValueError('Invalid matched inputs or weight')
    original, crop = unit(original), unit(crop)
    if original.shape != crop.shape or crop.shape[1] != 768:
        raise ValueError('Expected aligned 768-D vectors')
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids) or len({r['crop_sha256'] for r in rows}) != len(rows) or len({r['source_sha256'] for r in rows}) != len(rows):
        raise ValueError('Duplicate IDs, crops or source images; freeze explicit paired cohort first')
    context = [{f:value(r,f) for f in FIELDS if value(r,f) is not None} for r in rows]
    labels = [value(r,'gardiner_label') for r in rows]
    groups = [value(r,'document_component') or value(r,'source_document') for r in rows]
    eligible = [i for i,r in enumerate(rows) if r['source_id']=='exploratory-mmm-egyptian-reference' and labels[i] and groups[i]]
    report = {'status':'DEVELOPMENT_DESCRIPTIVE_ONLY', 'weight':weight, 'matched':len(rows), 'metadata_coverage':{f:sum(f in m for m in context) for f in FIELDS}, 'labelled_grouped':len(eligible), 'notes':['Leave-document-out, not reserved or artefact-disjoint unless grouping verified. No training. Vocabulary fitted separately to each reference fold. Metadata-only ties resolved by observation ID; report tie rates.']}
    if len({groups[i] for i in eligible}) < 2:
        return {**report,'status':'BLOCKED_NO_GROUPED_COHORT'}
    all_ranks=[]; all_labels=[]; paired={k:[] for k in ('original','crop','metadata','fused')}; paired_labels=[]; tie_count=0
    for group in sorted({groups[i] for i in eligible}):
        refs=[j for j in eligible if groups[j]!=group]
        qs=[i for i in eligible if groups[i]==group]
        vocab=sorted({(f,v) for j in refs for f,v in context[j].items()})
        for i in qs:
            all_ranks.append(ranks_for(crop[i],crop[refs],labels,groups,i,refs,ids)); all_labels.append(labels[i])
        if not vocab: continue
        mat=np.asarray([[context[i].get(f)==v for f,v in vocab] for i in range(len(rows))],dtype=float)
        norms=np.linalg.norm(mat,axis=1); valid=norms>0
        mat[valid]/=norms[valid,None]
        r=[j for j in refs if valid[j]]
        if not r: continue
        fused=np.concatenate([crop*np.sqrt(1-weight),mat*np.sqrt(weight)],axis=1)
        for i in qs:
            if not valid[i]: continue
            scores=mat[r]@mat[i]; tie_count+=int(np.count_nonzero(np.isclose(scores,scores.max(),atol=1e-10,rtol=0))>1)
            paired_labels.append(labels[i])
            for k,x in [('original',original),('crop',crop),('metadata',mat),('fused',fused)]:
                paired[k].append(ranks_for(x[i],x[r],labels,groups,i,r,ids))
    report['all_eligible_crop']=metrics(all_ranks,all_labels)
    if not paired_labels: return {**report,'status':'BLOCKED_NO_USABLE_PAIRED_METADATA'}
    report.update(paired={k:metrics(v,paired_labels) for k,v in paired.items()},metadata_top_tie_queries=tie_count,paired_queries=len(paired_labels),excluded_from_paired=len(all_labels)-len(paired_labels))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--snapshot',type=Path,required=True); p.add_argument('--paired-run',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--weight',type=float,default=.25); a=p.parse_args()
    snapshot=json.loads(a.snapshot.read_text()); summary=json.loads((a.paired_run/'summary.json').read_text())
    if summary.get('status')!='PAIRED_COMPARISON' or summary.get('snapshot_sha256')!=digest(a.snapshot): raise ValueError('Paired run does not match frozen snapshot')
    lookup={r['id']:r for r in snapshot['records']}
    if len(lookup)!=len(snapshot['records']): raise ValueError('Repeated snapshot ID')
    path=a.paired_run/'vectors.npz'
    with np.load(path,allow_pickle=False) as data:
        rows=[lookup[int(i)] for i in data['observation_ids']]; crop=data['visual_crop']; original=data['original']
        if not np.allclose(unit(crop),unit([r['vector'] for r in rows]),atol=1e-5): raise ValueError('Crop vectors differ from snapshot')
        report=evaluate(rows,original,crop,a.weight)
    report.update(snapshot_sha256=digest(a.snapshot),vectors_sha256=digest(path),profile_key=snapshot['profile_key'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
