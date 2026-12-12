"""Compare visual and descriptive metadata representations of current reviewed observations."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from . import pg_multiscript_explorer as ex
from .pg_observation_review_import import api, write_json

FIELDS=('style','material','region','period','site')
MISSING={'','-','?','unknown','uncertain','n/a','none','null','not recorded'}


def metadata(row):
    result={}
    for field in FIELDS:
        assertions=[a for a in row['metadata_assertions'] if a.get('field')==field and a.get('status') in ('VERIFIED','SOURCE_RECORDED') and a.get('scope') in ('SOURCE_RECORD','EXPLORATORY_SOURCE_HINT','OBSERVATION') and isinstance(a.get('value'),(str,int,float))]
        values={str(a['value']).strip().casefold() for a in assertions}-MISSING
        if len(values)==1: result[field]=next(iter(values))
    return result


def representations(records,weight=.25):
    if not 0<weight<1: raise ValueError('Weight must lie between zero and one')
    rows=[]; vectors=[]; seen=set(); seen_ids=set(); duplicates=[]
    for raw in records:
        if raw['id'] in seen_ids: raise ValueError('Repeated observation id')
        seen_ids.add(raw['id']); sha=raw['crop_sha256']; v=np.asarray(raw['vector'],dtype=np.float32)
        if not ex.is_sha(sha) or v.shape!=(768,) or not np.isfinite(v).all() or abs(np.linalg.norm(v)-1)>1e-3: raise ValueError('Invalid stored vector')
        if sha in seen: duplicates.append(raw['id']); continue
        seen.add(sha); vectors.append(v/np.linalg.norm(v))
        row={k:v for k,v in raw.items() if k!='vector'}; row.update(collection=raw['source_id'],record_id=str(raw['id']),content_granularity='CONFIRMED_SINGLE_SIGN',source_script_hint=str(raw.get('script_id') or 'Unknown'),context_features=metadata(raw)); rows.append(row)
    if len(rows)<4: raise ValueError('At least four distinct reviewed and embedded crops required')
    x=np.stack(vectors); vocab=sorted({(k,v) for r in rows for k,v in r['context_features'].items()})
    if not vocab: raise ValueError('No eligible contextual metadata; enrich reviewed records before comparison')
    m=np.asarray([[r['context_features'].get(k)==v for k,v in vocab] for r in rows],dtype=np.float32)
    norm=np.linalg.norm(m,axis=1,keepdims=True); m=np.divide(m,norm,out=np.zeros_like(m),where=norm>0)
    combined=np.concatenate([x*np.sqrt(1-weight),m*np.sqrt(weight)],axis=1); combined/=np.linalg.norm(combined,axis=1,keepdims=True)
    return rows,x,combined,vocab,duplicates


def run(records,output,profile_key,seed=2026,weight=.25,skip_umap=False):
    output=Path(output).resolve(); rows,x,fused,vocab,duplicates=representations(records,weight)
    if output.exists(): raise ValueError('Fresh output required')
    output.mkdir(parents=True); matches={}
    for name,v in [('visual',x),('context',fused)]:
        dest=output/name; dest.mkdir(); matches[name]=ex.neighbour_lists(v,rows); ex.render(dest,rows,ex.projections(v,seed,skip_umap),matches[name]); page=dest/'index.html'
        label='Reviewed signs | Raw visual' if name=='visual' else 'Reviewed signs | Descriptive visual + context'
        description='Raw 768-dimensional crop features.' if name=='visual' else f'Descriptive concatenation of visual features and source-recorded categorical metadata; weight {weight}. Not a trained model. Missing fields are zero; vectors with no metadata reduce to visual-only.'
        page.write_text(page.read_text().replace('Multiscript visual evidence',label).replace('Exploratory raw 768-dimensional image embeddings. Collection labels are source hints, not verified script identities. Projections do not establish historical relationships.',description+' Projections do not establish historical relationships.').replace('original 768-dimensional space','selected high-dimensional representation').replace('Nearest visual matches','Nearest matches'),encoding='utf-8')
    overlaps=[]
    for a,b in zip(matches['visual'],matches['context']):
        i={j for j,_ in a['all']}; j={j for j,_ in b['all']}; overlaps.append(len(i&j)/len(i|j))
    summary={'status':'DESCRIPTIVE_OBSERVATION_COMPARISON_ONLY','profile_key':profile_key,'records':len(rows),'duplicate_crops_excluded':duplicates,'metadata_fields':list(FIELDS),'metadata_coverage':dict(Counter(k for r in rows for k in r['context_features'])),'metadata_vocabulary':vocab,'metadata_weight':weight,'records_with_metadata':sum(bool(r['context_features']) for r in rows),'mean_top10_neighbour_jaccard':float(np.mean(overlaps)),'visual_dimension':x.shape[1],'combined_dimension':fused.shape[1],'seed':seed,'notes':['No training or persisted learned vectors. Only current confirmed observation crop embeddings. Source-recorded context is not necessarily independently verified. Separate projection fits have arbitrary axes. Metadata-only change is descriptive, not a performance improvement.']}
    write_json(output/'summary.json',summary); write_json(output/'neighbour_changes.json',[{'observation_id':r['id'],'jaccard':o} for r,o in zip(rows,overlaps)]); np.savez_compressed(output/'vectors.npz',observation_ids=np.asarray([r['id'] for r in rows]),revisions=np.asarray([r['revision'] for r in rows]),visual=x,descriptive_context=fused)
    print(json.dumps(summary,indent=2)); return summary


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--profile-key',required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--limit',type=int,default=1000); p.add_argument('--seed',type=int,default=2026); p.add_argument('--weight',type=float,default=.25); p.add_argument('--skip-umap',action='store_true'); a=p.parse_args()
    records=api('/research/observations/analysis?'+urlencode({'profileKey':a.profile_key,'limit':a.limit})); run(records,a.output,a.profile_key,a.seed,a.weight,a.skip_umap)

if __name__=='__main__': main()
