"""Measure evidence availability by namespace, without treating references as images."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from pictoglyphml.experiments.inventory_common import new_output,finish,digest,write_csv
from pictoglyphml.experiments.research_source_common import completed_report,read_jsonl,recheck
from pictoglyphml.experiments.visualisation_charts import FigureCollection


def measure(cat,obs,threshold):
    """Count references, distinct declared hashes and verified image hashes separately."""
    if threshold<1: raise ValueError('Positive threshold required')
    counts=defaultdict(Counter); declared=defaultdict(set); verified=defaultdict(set)
    keys={(r['namespace'],r['sign_id']) for r in cat}
    for r in obs:
        k=(r.get('namespace'),r.get('sign_id'))
        if k not in keys or r.get('identity_status') not in {'EXACT_CATALOGUE_REFERENCE','EXACT_SOURCE_LABEL'}: continue
        counts[k][r['evidence_type']]+=1
        if r.get('source_declared_image_sha256'): declared[k].add(r['source_declared_image_sha256'])
        if r.get('image_sha256'): verified[k].add(r['image_sha256'])
    rows=[]
    for r in cat:
        k=(r['namespace'],r['sign_id']); n=len(verified[k]); status='NO_VERIFIED_IMAGE_IN_STAGED_REPORTS' if n==0 else 'RARE_VERIFIED_IMAGE_HASH' if n<=threshold else 'REPRESENTED_VERIFIED_IMAGE_HASH'
        rows.append((*k,r.get('catalogue_role','SOURCE_CATALOGUE_ENTRY'),sum(counts[k].values()),counts[k]['SOURCE_GRAPH_REFERENCE'],counts[k]['CATALOGUE_DRAWING_REFERENCE'],counts[k]['SOURCE_CHARACTER_ANNOTATION'],len(declared[k]),n,status))
    return rows


def analyse(source,output,threshold=10):
    """Audit the combined catalogue's evidence coverage and publish plots."""
    source=Path(source).resolve(strict=True); _,paths,hashes=completed_report(source,['catalogue.jsonl','observations.jsonl']);rows=measure(read_jsonl(paths['catalogue.jsonl']),read_jsonl(paths['observations.jsonl']),threshold)
    output=new_output(output,source);write_csv(output/'coverage.csv',['namespace','sign_id','catalogue_role','references','graph_references','drawing_references','character_annotations','distinct_declared_hashes','distinct_verified_hashes','status'],rows)
    grouped=defaultdict(Counter)
    for row in rows: grouped[row[0]][row[-1]]+=1
    labels=sorted(grouped); statuses=['NO_VERIFIED_IMAGE_IN_STAGED_REPORTS','RARE_VERIFIED_IMAGE_HASH','REPRESENTED_VERIFIED_IMAGE_HASH'];f=FigureCollection(output);f.bars('coverage','Verified image availability in staged reports',labels,{s:[grouped[k][s] for k in labels] for s in statuses})
    recheck(source,hashes)
    return finish(output,f,'Multiscript evidence coverage',['Zero means no verified image hash in the supplied reports only, not absent from the historical record or the complete inventory. Distinct image hashes are not necessarily distinct artefacts. No historical frequency or class balance inferred across evidence types.'],dict(schema_version=1,source=str(source),inputs=hashes,threshold=threshold,catalogue_entries=len(rows),status_counts=dict(Counter(r[-1] for r in rows)),code_sha256=digest(__file__)))


def main():
    """Analyse one combined catalogue."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--rare-threshold',type=int,default=10);a=p.parse_args();analyse(a.source,a.output,a.rare_threshold)


if __name__=='__main__': main()
