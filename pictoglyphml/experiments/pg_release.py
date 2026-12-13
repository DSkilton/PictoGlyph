"""Stage paired evidence and create explicitly reviewed, immutable observation releases."""
from __future__ import annotations
import argparse
import copy
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from . import pg_observations as o
from . import pg_research_common as c
from . import pg_metadata_enrichment as m

REVIEW_FIELDS = ['observation_id','revision_sha256','artefact_id','inscription_id','partition','reviewer','review_evidence','boxes_reviewed','rights_reviewed','rights_evidence','metadata_json']
REL_FIELDS = ['observation_id','parallel_group','reviewer','evidence']
HISTORICAL = ('material','region','place','period','date_from','date_to','latitude','longitude','culture','religion')


def jsonl(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip(): yield json.loads(line)


def fresh(output, *protected):
    output = Path(output).resolve()
    if output.exists() or any(output.is_relative_to(Path(p).resolve()) for p in protected):
        raise ValueError('Choose a new output directory outside the input directories')
    output.mkdir(parents=True, exist_ok=False)
    return output


def write_export(output, records, provenance):
    if not records: raise ValueError('No records to export')
    if len({r['observation_id'] for r in records}) != len(records): raise ValueError('Duplicate observation ID')
    ids = [s['occurrence_id'] for r in records for s in r['occurrences']]
    if len(ids) != len(set(ids)): raise ValueError('Repeated occurrence ID')
    o.audit_partitions(records)
    with (output/'observations.jsonl').open('x', encoding='utf-8') as stream:
        for r in records: stream.write(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n')
    c.write_json(output/'manifest.json', {'schema_version':1, 'observations_sha256':c.sha(output/'observations.jsonl'), 'implementation_sha256':c.sha(__file__), 'exported_observations':len(records), 'training_approved':False, **provenance})
    c.write_json(output/'audit.json', m.audit(records))
    o.load_export(output)


def stage_mummy(root, output):
    base = root/'scripts/egyptian-mummy/extracted/MuMMy'
    records, issues = [], []
    for labels in sorted(base.glob('*/labels/*_labels.json')):
        level = labels.parent.parent.name
        split = labels.name.removesuffix('_labels.json')
        if level not in ('clauses','paragraphs') or split not in ('train','test'): continue
        label_hash = c.sha(labels)
        # Exact filename within the same granularity; never infer a source document from its stem.
        index = defaultdict(list)
        for p in sorted(labels.parent.parent.rglob('*')):
            if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg','.tif','.tiff'):
                index[p.name].append(p)
        seen = set()
        rows = json.loads(labels.read_text(encoding='utf-8-sig'))
        if not isinstance(rows,list): raise ValueError(f'Expected list: {labels}')
        for i, row in enumerate(rows):
            name = row.get('file_name') if isinstance(row,dict) else None
            if not isinstance(name,str) or not name or Path(name).name != name or name in seen:
                raise ValueError(f'Missing, unsafe or repeated filename in {labels}, row {i}')
            seen.add(name)
            candidates = index.get(name,[])
            image = None
            if len(candidates)==1:
                path = candidates[0].resolve()
                if path.is_relative_to(base.resolve()):
                    parts = {s.lower() for s in path.relative_to(base.resolve()).parts[:-1]}
                    opposite = 'test' if split=='train' else 'train'
                    if opposite not in parts: image = path
            status = 'EXACT_FILENAME_CANDIDATE' if image else 'MISSING_OR_AMBIGUOUS_IMAGE'
            record = {'record_id':'mummy-'+o.digest([level,split,label_hash,i]),'granularity':level,'source_split':split,'label_path':str(labels),'label_sha256':label_hash,'label_row':i,'source_record':row,'image_path':str(image) if image else None,'image_sha256':c.sha(image) if image else None,'association_status':status,'artefact_id':None,'source_document_id':None,'training_approved':False,'note':'Whole image paired to source text only; no per-token boxes or reading-order reconstruction.'}
            records.append(record)
            if not image: issues.append({'record_id':record['record_id'],'file_name':name,'granularity':level,'source_split':split,'candidate_count':len(candidates),'status':status})
    if not records: raise ValueError('No MuMMy label files found')
    with (output/'mummy_pairs.jsonl').open('x',encoding='utf-8') as stream:
        for r in records: stream.write(json.dumps(r,ensure_ascii=False)+'\n')
    m.csv_out(output/'mummy_issues.csv',['record_id','file_name','granularity','source_split','candidate_count','status'],issues)
    m.csv_out(output/'mummy_review.csv',['record_id','image_sha256','source_document_id','artefact_id','rights_evidence','reviewer','association_evidence'],({'record_id':r['record_id'],'image_sha256':r['image_sha256']} for r in records if r['image_sha256']))
    split_by_hash = defaultdict(set)
    for r in records:
        if r['image_sha256']: split_by_hash[r['image_sha256']].add(r['source_split'])
    return {'records':len(records),'by_granularity_split':dict(Counter(r['granularity']+'/'+r['source_split'] for r in records)),'association_statuses':dict(Counter(r['association_status'] for r in records)),'cross_source_split_hashes':sorted(h for h,p in split_by_hash.items() if len(p)>1),'training_approved':False,'note':'Clause/paragraph overlap, source-document grouping, rights and label associations still require review; source test labels not for model selection.'}


def museum_candidates(root, output):
    path=root/'manifests/met-catalogue-v2/met-candidates.jsonl'
    fields=['object_id','title','object_url','accession','material','date','period','local_image_path','image_sha256','inscription_id','reviewer','association_evidence','rights_evidence','regions_json']
    count=0
    with (output/'museum_review.csv').open('x',encoding='utf-8',newline='') as stream:
        import csv
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in jsonl(path):
            meta=r.get('metadata',{})
            if meta.get('Department')!='Egyptian Art' or r.get('publicDomainReportedByCsv') is not True: continue
            writer.writerow(dict(object_id=r['objectId'],title=meta.get('Title'),object_url=r.get('objectUrl'),accession=meta.get('Object Number'),material=meta.get('Medium'),date=meta.get('Object Date'),period=meta.get('Period')));count+=1
    return {'candidates':count,'catalogue_sha256':c.sha(path),'note':'Screened, not confirmed inscriptions. Fill only reviewed rows with local image and region evidence.'}


def museum_records(root, review):
    rows = [r for r in c.read_csv(review) if r.get('local_image_path','').strip()]
    wanted={r['object_id'] for r in rows}
    catalogue=root/'manifests/met-catalogue-v2/met-candidates.jsonl'
    records={}
    for r in jsonl(catalogue):
        key=str(r.get('objectId'))
        if key in wanted:
            if key in records: raise ValueError(f'Duplicate MET object {key}')
            records[key]=r
    if wanted!=set(records): raise ValueError('Museum review refers to unknown MET object')
    source_hash=c.sha(catalogue)
    observations=[]
    for r in rows:
        if not all(str(r.get(k,'')).strip() for k in ('object_id','inscription_id','image_sha256','reviewer','association_evidence','rights_evidence','regions_json')): raise ValueError('Museum row requires explicit reviewed image, rights and sign annotations')
        source=(root/Path(r['local_image_path'])).resolve(strict=True)
        if not source.is_relative_to(root.resolve()) or c.sha(source)!=r['image_sha256']: raise ValueError('Museum image path/hash mismatch')
        cat=records[r['object_id']]; meta=cat['metadata']
        if meta.get('Department')!='Egyptian Art' or cat.get('publicDomainReportedByCsv') is not True: raise ValueError('Museum row not in screened public-domain Egyptian catalogue')
        with Image.open(source) as im:
            width,height=im.size
            if im.getexif().get(274,1)!=1: raise ValueError('Review image orientation first')
        regions=json.loads(r['regions_json'])
        if not isinstance(regions,list) or not regions: raise ValueError('Reviewed regions must be a nonempty JSON array')
        oid='met-'+o.digest([r['object_id'],r['image_sha256'],r['inscription_id']]); occurrences=[]
        for i,region in enumerate(regions):
            box=region.get('bbox'); code=region.get('gardiner')
            if not isinstance(box,list) or len(box)!=4 or any(type(v) is not int for v in box) or not (0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height): raise ValueError('Invalid reviewed museum crop')
            if code is not None and (not isinstance(code,str) or not m.canonical(code)): raise ValueError('Use a complete catalogue code or null')
            occurrences.append({'occurrence_id':'occ-'+o.digest([oid,i,box]),'bbox':box,'catalogue_code':f'Gardiner:{code}' if code else None,'symbol_name':None,'identity_status':'SOURCE_PROVIDED_UNVERIFIED' if code else 'UNKNOWN','metadata':{},'source_assertion':{'dataset':'MET_REVIEW','gardiner':code,'region':region,'reviewer':r['reviewer'],'evidence':r['association_evidence']},'review_status':'PENDING'})
        metadata={}
        source_url=cat.get('objectUrl') or f'https://www.metmuseum.org/art/collection/search/{r["object_id"]}'
        for field,col in [('material','Medium'),('culture','Culture'),('period','Period')]:
            if m.clean(meta.get(col)): metadata[field]=m.assertion(meta[col],source_url,source_field=col,catalogue_sha256=source_hash,association_evidence=r['association_evidence'])
        if m.clean(meta.get('Object Date')):
            try:
                lo,hi=int(meta['Object Begin Date']),int(meta['Object End Date'])
                if lo and hi and lo<=hi:
                    for field,value in [('date_from',lo),('date_to',hi)]: metadata[field]=m.assertion(value,source_url,source_field='Object Begin/End Date',catalogue_sha256=source_hash)
            except (ValueError,KeyError,TypeError): pass
        obs={'schema_version':1,'observation_id':oid,'artefact_id':'MET:'+r['object_id'],'inscription_id':'MET:'+r['object_id']+':'+r['inscription_id'],'partition':'unassigned','grouping_status':'PROVISIONAL_MUSEUM_REVIEW','review':dict(r),'source_image':{'image_path':str(source),'image_sha256':r['image_sha256'],'width':width,'height':height,'orientation':'1','dataset':'MET_REVIEW','split_group':'MET:'+r['object_id']},'source_lines':[],'metadata':metadata,'occurrences':occurrences,'reading_order':None,'geometry_eligible':True,'museum_catalogue_evidence':{'record':cat,'catalogue_sha256':source_hash,'review_csv_sha256':c.sha(review)}}
        obs['revision_sha256']=o.digest(obs);observations.append(obs)
    return observations


def review_template(records, output):
    m.csv_out(output/'release_review.csv',REVIEW_FIELDS,({'observation_id':r['observation_id'],'revision_sha256':r['revision_sha256'],'artefact_id':r.get('artefact_id'),'inscription_id':r.get('inscription_id'),'metadata_json':json.dumps(r['metadata'],ensure_ascii=False)} for r in records))
    m.csv_out(output/'parallel_review.csv',REL_FIELDS,({'observation_id':r['observation_id']} for r in records))


def reviewed_release(records, review, relevance, root):
    by_id={r['observation_id']:r for r in records}; selected=[]; seen=set()
    for r in c.read_csv(review):
        if not r.get('partition','').strip(): continue
        oid=r['observation_id']; obs=copy.deepcopy(by_id.get(oid))
        if obs is None or oid in seen or r['revision_sha256']!=obs['revision_sha256']: raise ValueError('Unknown, repeated or stale review row')
        seen.add(oid)
        if r['partition'] not in o.PARTITIONS or obs['partition']!='unassigned' or not obs['geometry_eligible'] or r['boxes_reviewed']!='YES' or r['rights_reviewed']!='YES' or not all(r.get(k,'').strip() for k in ('artefact_id','inscription_id','reviewer','review_evidence','rights_evidence')): raise ValueError(f'Incomplete grouping, geometry or rights review: {oid}')
        if any(obs.get(k) and obs[k]!=r[k] for k in ('artefact_id','inscription_id')): raise ValueError(f'Existing artefact/inscription association conflicts: {oid}')
        path=Path(obs['source_image']['image_path']).resolve(strict=True)
        if not path.is_relative_to(root.resolve()) or c.sha(path)!=obs['source_image']['image_sha256']: raise ValueError(f'Image evidence mismatch: {oid}')
        supplied=o.metadata(r.get('metadata_json'))
        for field,assertion in supplied.items():
            if field in obs['metadata'] and obs['metadata'][field]!=assertion: raise ValueError(f'Conflicting existing assertion: {oid} {field}')
            obs['metadata'][field]=assertion
        obs.update(artefact_id=r['artefact_id'],inscription_id=r['inscription_id'],partition=r['partition'],grouping_status='REVIEWED',review=dict(r))
        obs['revision_sha256']=o.digest({k:v for k,v in obs.items() if k!='revision_sha256'});selected.append(obs)
    o.audit_partitions(selected)
    rel={}
    for r in c.read_csv(relevance):
        if not r.get('parallel_group','').strip(): continue
        oid=r['observation_id']
        if oid in rel or oid not in seen or not all(r.get(k,'').strip() for k in REL_FIELDS): raise ValueError('Unknown or incomplete independent parallel annotation')
        rel[oid]=r
    if set(rel)!=seen: raise ValueError('Every released observation needs independent relevance evidence')
    parts={p:[r for r in selected if r['partition']==p] for p in o.PARTITIONS}
    groups={p:{rel[r['observation_id']]['parallel_group'] for r in rows} for p,rows in parts.items()}
    if len(groups['reference'])<2 or any(len(groups['reference']&groups[p])<2 for p in ('validation','test')): raise ValueError('Need at least two reference-supported parallel groups in both validation and test')
    historical={field:sorted({json.dumps(r['metadata'][field]['value'],sort_keys=True) for r in parts['reference'] if r['metadata'].get(field,{}).get('status') in ('VERIFIED','SOURCE_RECORDED')}) for field in HISTORICAL}
    if not any(len(values)>1 for values in historical.values()): raise ValueError('No variation in independently recorded historical reference metadata; not ready for contextual training')
    return selected,rel,{'partitions':{p:len(rows) for p,rows in parts.items()},'historical_reference_values':historical,'note':'Reviewer assertions are required; software does not authenticate scholarly claims. Exact crop leakage is checked after embedding.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    for name in ('stage','museum','release'):
        p=sub.add_parser(name);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
        if name=='stage': p.add_argument('--observations',type=Path,required=True)
        if name=='museum': p.add_argument('--review',type=Path,required=True)
        if name=='release':
            p.add_argument('--observations',type=Path,nargs='+',required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--relevance',type=Path,required=True)
    a=parser.parse_args()
    if a.command=='stage':
        records,_=o.load_export(a.observations);out=fresh(a.output,a.root,a.observations)
        review_template(records,out);report={'mummy':stage_mummy(a.root,out),'met':museum_candidates(a.root,out)};c.write_json(out/'readiness.json',report);print(json.dumps(report,indent=2))
    elif a.command=='museum':
        records=museum_records(a.root,a.review);out=fresh(a.output,a.root,a.review.parent);write_export(out,records,{'museum_review_sha256':c.sha(a.review)});review_template(records,out)
    else:
        records=[]
        for p in a.observations: records.extend(o.load_export(p)[0])
        if len({r['observation_id'] for r in records})!=len(records): raise ValueError('Duplicate source observations')
        selected,rel,report=reviewed_release(records,a.review,a.relevance,a.root);out=fresh(a.output,a.root,*a.observations)
        write_export(out,selected,{'release_review_sha256':c.sha(a.review),'source_manifests':{str(p):c.sha(p/'manifest.json') for p in a.observations},'review_gate_passed':True})
        for name,part in [('development_relevance.csv',False),('test_relevance.csv',True)]:m.csv_out(out/name,REL_FIELDS,({k:rel[r['observation_id']][k] for k in REL_FIELDS} for r in selected if (r['partition']=='test')==part))
        c.write_json(out/'release_audit.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__': main()
