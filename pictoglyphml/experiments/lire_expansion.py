"""Prepare a larger independent draft without reusing original pilot groups."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from pictoglyphml.training.sequence.lire import digest
from pictoglyphml.training.sequence.lire_release import draft, load_candidates
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

PILOT_SHA='5619e280bf39228030f4af6137c683ede21f56f1d58a07d2a20b77b3ed98b40d'
CANDIDATE_SHA='a62e9afd1b7095968980261d1c1aaf24c7a09fd41a1976bfe47f5e14bba61a5c'


def cross_pairs(new, old, threshold=.85):
    texts=[''.join(r['signs']) for r in [*new,*old]]
    matrix=normalize(CountVectorizer(analyzer='char',ngram_range=(3,4),lowercase=False,binary=True,dtype='float64').fit_transform(texts))
    reference=matrix[len(new):]
    for start in range(0,len(new),128):
        scores=(matrix[start:min(start+128,len(new))]@reference.T).tocoo()
        for i,j,score in zip(scores.row,scores.col,scores.data):
            if score>=threshold-1e-12:
                yield {'new_id':new[start+int(i)]['id'],'original_id':old[int(j)]['id'],'cosine':float(score)}


def prepare(candidates,original,output,limit=10000):
    if output.exists() or output.resolve().is_relative_to(candidates.parent.resolve()) or output.resolve().is_relative_to(original.parent.resolve()):
        raise ValueError('Choose a new independent evidence directory')
    if digest(candidates)!=CANDIDATE_SHA or digest(original)!=PILOT_SHA:
        raise ValueError('Original evidence mismatch')
    source_summary=json.loads((candidates.parent/'summary.json').read_text())
    old=[json.loads(line) for line in original.open()]
    blocked={r['provisional_group'] for r in old}
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.lire-expansion-',dir=output.parent) as temp:
        stage=Path(temp)/'expansion'; stage.mkdir(); pool=stage/'candidate-pool'; pool.mkdir(); counts=Counter(); omitted=Counter()
        path=pool/'candidates.jsonl'
        with path.open('x') as f:
            for r in load_candidates(candidates):
                if r['provisional_group'] in blocked: omitted['original_pilot_component']+=1; continue
                c=r['context']
                if c['date_end'] < -50 or c['date_start'] > 350: omitted['outside_experimental_window']+=1; continue
                f.write(json.dumps(r,allow_nan=False)+'\n'); counts[r['provisional_group']]+=1
        (pool/'summary.json').write_text(json.dumps({'candidates_sha256':digest(path),'source_sha256':source_summary['source_sha256'],'candidate_rows':sum(counts.values()),'provisional_groups':len(counts),'training_approved':False,'parent_candidate_sha256':CANDIDATE_SHA},indent=2))
        report=draft(path,stage/'draft',limit=limit,seed=42,threshold=.85)
        new=[json.loads(line) for line in (stage/'draft/draft.jsonl').open()]
        pairs=list(cross_pairs(new,old)); flagged={p['new_id'] for p in pairs}; groups={r['group'] for r in new if r['id'] in flagged}
        exclusions=[r['id'] for r in new if r['group'] in groups]
        with (stage/'cross-pilot-pairs.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['new_id','original_id','cosine']); w.writeheader(); w.writerows(pairs)
        review_path=stage/'draft/review-template.json'; review=json.loads(review_path.read_text()); review['excluded_ids']=exclusions; review['notes']+=' Cross-pilot exclusion list must be retained; verify cross-pilot-pairs.csv. No original pilot records may be used for expanded training.'; review_path.write_text(json.dumps(review,indent=2))
        final={'original_draft_sha256':PILOT_SHA,'original_candidates_sha256':CANDIDATE_SHA,'excluded_pool_rows':dict(omitted),'draft_rows':len(new),'cross_pilot_pairs':len(pairs),'proposed_excluded_rows':len(exclusions),'remaining_rows':len(new)-len(exclusions),'remaining_partitions':dict(Counter(r['proposed_partition'] for r in new if r['group'] not in groups)),'cross_pairs_sha256':digest(stage/'cross-pilot-pairs.csv'),'draft_sha256':report['draft_sha256'],'training_approved':False,'test_evaluated':False,'limitations':['Original draft used solely for exclusion auditing, including reserved groups; no scoring.','Direct cross-pilot 3–4 gram cosine matches at 0.85 excluded with entire new connected components; not exhaustive historical duplicate reconciliation.','Review and explicit publication required. Do not use expanded cohort to tune or retest the original pilot.']}
        (stage/'summary.json').write_text(json.dumps(final,indent=2));
        if digest(candidates)!=CANDIDATE_SHA or digest(original)!=PILOT_SHA: raise ValueError('Source changed')
        if output.exists(): raise FileExistsError(output)
        stage.rename(output)
    return final


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('candidates','original','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--limit',type=int,default=10000); a=p.parse_args()
    print(json.dumps(prepare(a.candidates,a.original,a.output,a.limit),indent=2))


if __name__=='__main__': main()
