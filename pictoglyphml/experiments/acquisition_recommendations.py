"""Rank explicitly reviewed acquisition candidates by practical research value."""
import argparse
import json
from pathlib import Path

from pictoglyphml.experiments.inventory_common import digest, new_output, finish, write_csv
from pictoglyphml.experiments.visualisation_charts import FigureCollection
from pictoglyphml.experiments.multiscript_metadata_analysis import read_unique


def recommend(profile, candidates):
    """Keep missing source coverage distinct from a measured zero."""
    inventory=read_unique(profile,'source')
    rows=[]; seen=set()
    for item in candidates:
        name=item['name']; source=item['source']; effort=item['effort']; annotations=item['annotations']; priority=item['research_priority']
        if name in seen or any(type(v)!=int or not 1<=v<=3 for v in (effort,annotations,priority)):
            raise ValueError(f'Invalid or duplicate candidate: {name}')
        seen.add(name)
        count=int(inventory[source]['valid']) if source in inventory else None
        status=item['status']
        if status not in ('EXISTING_ADAPTER','BULK_CANDIDATE','VERIFY_DOWNLOAD','DEFERRED'):
            raise ValueError(f'Invalid status: {status}')
        score=priority+annotations+(4-effort) if status!='DEFERRED' else None
        rows.append(dict(item, observed_source_records=count, heuristic_score=score))
    return sorted(rows,key=lambda r:(r['status']=='DEFERRED',-(r['heuristic_score'] or 0),r['name']))


def analyse(profile, candidates, output):
    """Create a transparent acquisition shortlist without downloading anything."""
    output=new_output(output,profile,candidates)
    data=json.loads(Path(candidates).read_text(encoding='utf-8'))
    rows=recommend(profile,data)
    columns=['name','source','status','research_priority','annotations','effort','observed_source_records','heuristic_score','licence','url','next_action']
    write_csv(output/'acquisition_plan.csv',columns,([r[k] for k in columns] for r in rows))
    figures=FigureCollection(output)
    active=[r for r in rows if r['heuristic_score'] is not None]
    figures.bars('candidate_scores','Acquisition priority (researcher-defined heuristic)',[r['name'] for r in active],{'Research priority':[r['research_priority'] for r in active],'Annotation value':[r['annotations'] for r in active],'Ease':[4-r['effort'] for r in active]},stacked=True,ylabel='Heuristic points')
    return finish(output,figures,'Acquisition recommendations',['Scores are subjective planning inputs (1–3 each), not a measured model benefit. Missing source count means not found under that exact name, not absent from the machine.','MET is deliberately deferred. No network requests, downloads, licence acceptance or approval are performed.'],{'profile_sha256':digest(profile),'candidate_sha256':digest(candidates),'candidates':rows})


def main():
    """Rank a local candidate catalogue."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profile',type=Path,required=True);p.add_argument('--candidates',type=Path,default=Path(__file__).with_name('acquisition_candidates.json'));p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();analyse(a.profile,a.candidates,a.output)


if __name__=='__main__':main()
