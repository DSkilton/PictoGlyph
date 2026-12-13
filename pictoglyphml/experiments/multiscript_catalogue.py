"""Combine staged catalogues without conflating source identifiers or evidence types."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from pictoglyphml.experiments.inventory_common import new_output,finish,digest,write_csv
from pictoglyphml.experiments.research_source_common import completed_report,read_jsonl,write_jsonl,source_id,recheck
from pictoglyphml.experiments.visualisation_charts import FigureCollection


def combine(reports):
    """Keep source namespaces distinct and reject conflicting catalogue keys."""
    catalogue={}; observations=[]; seen=set(); unresolved=[]
    for report,cat,obs in reports:
        for row in cat:
            key=(source_id(row['namespace']),source_id(row['sign_id']))
            if key in catalogue: raise ValueError(f'Duplicate catalogue key: {key}')
            catalogue[key]={**row,'staged_report':report}
        for row in obs:
            oid=(report,source_id(row['observation_id']))
            if oid in seen: raise ValueError(f'Duplicate observation: {oid}')
            seen.add(oid)
            observations.append({**row,'staged_report':report})
    for row in observations:
        key=(row.get('namespace'),row.get('sign_id'))
        if key not in catalogue: unresolved.append((row['staged_report'],*key,row['observation_id']))
    return list(catalogue.values()),observations,unresolved


def analyse(sources,output):
    """Read verified adapter results and publish a namespaced catalogue."""
    sources=[Path(s).resolve(strict=True) for s in sources]; reports=[]; inputs={}
    if len(set(sources))!=len(sources): raise ValueError('Repeated source report')
    for source in sources:
        summary,paths,hashes=completed_report(source,['catalogue.jsonl','observations.jsonl']);inputs[str(source)]=hashes
        reports.append((str(source),read_jsonl(paths['catalogue.jsonl']),read_jsonl(paths['observations.jsonl'])))
    cat,obs,unresolved=combine(reports); output=new_output(output,*sources)
    write_jsonl(output/'catalogue.jsonl',cat);write_jsonl(output/'observations.jsonl',obs);write_csv(output/'unresolved.csv',['report','namespace','sign_id','observation_id'],unresolved)
    c=Counter(r['namespace'] for r in cat); e=Counter(r['evidence_type'] for r in obs)
    f=FigureCollection(output);f.bars('catalogue_counts','Source catalogue identities',list(c),{'Entries':list(c.values())});f.bars('evidence_counts','Different evidence types (not interchangeable)',list(e),{'References':list(e.values())})
    for source in sources: recheck(source,inputs[str(source)])
    return finish(output,f,'Unified namespaced catalogue',['No equivalence inferred between distinct namespaces. Source labels and authoritative catalogue entries are not interchangeable. Observations may be references, not verified visual examples.'],dict(schema_version=1,inputs=inputs,catalogue_entries=len(cat),observations=len(obs),unresolved=len(unresolved),code_sha256=digest(__file__)))


def main():
    """Combine explicit completed adapter directories."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();analyse(a.source,a.output)


if __name__=='__main__': main()
