"""Build immutable research InscriptionObservation exports from MEH line/sign manifests."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import pg_research_common as c

FIELDS = ('script', 'language', 'style', 'material', 'region', 'place', 'period', 'date_from', 'date_to', 'latitude', 'longitude', 'culture', 'religion', 'trade_routes', 'description')
CATEGORICAL = ('script', 'language', 'style', 'material', 'region', 'place', 'period', 'culture', 'religion', 'trade_routes')
NUMERIC = ('date_from', 'date_to', 'latitude', 'longitude')
PARTITIONS = ('reference', 'validation', 'test')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def line_key(row):
    return tuple(str(row.get(k, '')).strip() for k in ('dataset', 'annotation_sha256', 'record_index', 'line_index'))


def occurrence_id(row):
    return 'occ-' + digest([*line_key(row), str(row['sign_index'])])


def metadata(value):
    result = json.loads(value) if isinstance(value, str) and value.strip() else value or {}
    if not isinstance(result, dict):
        raise ValueError('metadata_json must be a field-to-assertion object')
    for name, assertion in result.items():
        if not isinstance(assertion, dict) or assertion.get('status') not in ('VERIFIED', 'SOURCE_RECORDED', 'UNCERTAIN', 'NOT_RECORDED', 'NOT_APPLICABLE', 'MODEL_SUGGESTED'):
            raise ValueError(f'Invalid metadata assertion: {name}')
        if assertion['status'] in ('VERIFIED', 'SOURCE_RECORDED', 'UNCERTAIN', 'MODEL_SUGGESTED') and (assertion.get('value') is None or assertion.get('value') == '' or not str(assertion.get('source', '')).strip()):
            raise ValueError(f'Metadata value and source required: {name}')
    return result


def status(m, field):
    return m.get(field, {}).get('status', 'NOT_RECORDED')


def box(row):
    try:
        x1,y1,x2,y2,w,h = (int(row[k]) for k in ('x1','y1','x2','y2','width','height'))
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h and str(row['orientation']) == '1'):
            return None
        return [x1,y1,x2,y2]
    except (ValueError, KeyError, TypeError):
        return None


def unique(rows, key):
    output = {}
    for row in rows:
        k = key(row)
        if k in output:
            raise ValueError(f'Duplicate key: {k}')
        output[k] = row
    return output


def build(rows, groups=None, sign_metadata=None):
    lines = unique([r for r in rows if r.get('level') == 'line'], line_key)
    signs = defaultdict(list)
    seen = set()
    for r in rows:
        if r.get('level') != 'sign':
            continue
        key = line_key(r)
        if key not in lines or not str(r.get('sign_index','')).strip():
            raise ValueError('Orphan sign or missing source sign index')
        oid = occurrence_id(r)
        if oid in seen:
            raise ValueError(f'Duplicate occurrence {oid}')
        seen.add(oid)
        signs[key].append(r)
    mapping = unique(groups or [], line_key)
    if set(mapping) - set(lines):
        raise ValueError('Grouping refers to unknown annotation line')
    sm = unique(sign_metadata or [], lambda r: r['occurrence_id'])
    if set(sm) - seen:
        raise ValueError('Sign metadata refers to unknown occurrence')
    grouped = defaultdict(list)
    for key, line in lines.items():
        if groups is not None and key not in mapping:
            continue
        row = mapping.get(key)
        oid = row['observation_id'].strip() if row else 'candidate-' + digest(key)
        if not oid:
            raise ValueError('Empty observation_id')
        grouped[oid].append((key,line,row))
    observations = []
    for oid, members in sorted(grouped.items()):
        first = members[0][1]
        review = members[0][2]
        common = ('artefact_id','inscription_id','partition','reviewer','review_evidence','boxes_reviewed','metadata_json')
        if review:
            if not all(str(review.get(k,'')).strip() for k in common[:-1]) or review['partition'] not in PARTITIONS or review['boxes_reviewed'] != 'YES':
                raise ValueError(f'{oid}: reviewed grouping requires artefact, inscription, partition, reviewer, evidence and boxes_reviewed=YES')
            if any(any((r.get(k) or '') != (review.get(k) or '') for k in common) for _,_,r in members):
                raise ValueError(f'{oid}: inconsistent grouping metadata')
        source_keys = {(r.get('image_path'),r.get('image_sha256'),r.get('width'),r.get('height'),r.get('split_group'),r.get('dataset')) for _,r,_ in members}
        if len(source_keys) != 1:
            raise ValueError(f'{oid}: multiple source images or incompatible page metadata; use separate observations')
        meta = metadata(review.get('metadata_json')) if review else {}
        occurrences = []
        for key,line,_ in members:
            for r in sorted(signs[key], key=lambda v: str(v['sign_index'])):
                if any(r.get(k) != line.get(k) for k in ('image_sha256','image_path','width','height','split_group')):
                    raise ValueError(f'{oid}: sign source differs from parent line')
                sid = occurrence_id(r)
                raw_code = str(r.get('gardiner') or '').strip()
                occurrences.append({'occurrence_id':sid, 'bbox':box(r), 'catalogue_code':f'Gardiner:{raw_code}' if raw_code else None, 'symbol_name':(sm.get(sid,{}).get('symbol_name') or None), 'identity_status':'SOURCE_PROVIDED_UNVERIFIED' if raw_code else 'UNKNOWN', 'metadata':metadata(sm.get(sid,{}).get('metadata_json')), 'source_assertion':dict(r), 'review_status':'BOX_REVIEW_AT_GROUP_LEVEL' if review else 'PENDING'})
        valid = bool(occurrences) and all(o['bbox'] is not None and o['source_assertion'].get('status') == 'SOURCE_PROVIDED_UNVERIFIED' for o in occurrences) and all(r.get('status') == 'SOURCE_PROVIDED_UNVERIFIED' for _,r,_ in members)
        if review and not valid:
            raise ValueError(f'{oid}: unresolved source annotation or invalid box; correct source in a new reviewed export first')
        obs = {'schema_version':1,'observation_id':oid,'artefact_id':review['artefact_id'] if review else None,'inscription_id':review['inscription_id'] if review else None,'partition':review['partition'] if review else 'unassigned','grouping_status':'REVIEWED' if review else 'PROVISIONAL_LINE_NOT_CONFIRMED_INSCRIPTION','review':dict(review) if review else None,'source_image':{k:first.get(k) for k in ('image_path','image_sha256','width','height','orientation','dataset','split_group')},'source_lines':[dict(r) for _,r,_ in members],'metadata':meta,'occurrences':occurrences,'reading_order':None,'geometry_eligible':valid}
        obs['revision_sha256'] = digest(obs)
        observations.append(obs)
    if not observations:
        raise ValueError('No observations exported')
    audit_partitions(observations)
    return observations


def audit_partitions(observations):
    keys = defaultdict(dict)
    for obs in observations:
        if obs['partition'] == 'unassigned':
            continue
        for name,value in [('artefact',obs['artefact_id']),('inscription',obs['inscription_id']),('image',obs['source_image']['image_sha256']),('source_group',obs['source_image']['split_group'])]:
            if not value or keys[name].setdefault(value,obs['partition']) != obs['partition']:
                raise ValueError(f'Missing or cross-partition {name}: {value}')


def audit(rows, observations):
    signs = [r for r in rows if r.get('level') == 'sign']
    def coverage(records):
        return {f:dict(Counter(status(r['metadata'],f) for r in records)) for f in FIELDS}
    sources = defaultdict(list)
    for obs in observations:
        sources[obs['source_image']['dataset']].append(obs)
    return {'source_rows':len(rows),'source_levels':dict(Counter(r.get('level') for r in rows)), 'source_statuses':dict(Counter(r.get('status') for r in rows)), 'source_sign_class_counts':dict(Counter(r.get('gardiner') or 'UNKNOWN' for r in signs)), 'source_signs_by_page':dict(Counter(r.get('split_group') or 'UNKNOWN' for r in signs)), 'observations':len(observations),'grouping_statuses':dict(Counter(o['grouping_status'] for o in observations)), 'geometry_eligible':sum(o['geometry_eligible'] for o in observations), 'signs_per_observation':dict(Counter(str(len(o['occurrences'])) for o in observations)), 'observations_per_artefact':dict(Counter(o['artefact_id'] or 'UNKNOWN' for o in observations)), 'observation_metadata_coverage':coverage(observations),'occurrence_metadata_coverage':coverage([s for o in observations for s in o['occurrences']]),'metadata_coverage_by_source':{k:coverage(v) for k,v in sources.items()},'notes':['Coverage is explicit assertions at each level, not inferred absence. Shared metadata is not duplicated into sign-level coverage.','Source label counts are not verified identities. No automatic detection, database import or human review performed by this script.']}


def load_export(directory):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    if c.sha(directory/'observations.jsonl') != manifest['observations_sha256']:
        raise ValueError('Observation export checksum mismatch')
    observations = [json.loads(line) for line in (directory/'observations.jsonl').read_text().splitlines()]
    if len({o['observation_id'] for o in observations}) != len(observations):
        raise ValueError('Duplicate observation IDs')
    for o in observations:
        if o['schema_version'] != 1 or digest({k:v for k,v in o.items() if k!='revision_sha256'}) != o['revision_sha256']:
            raise ValueError('Invalid observation revision')
    audit_partitions(observations)
    return observations,manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True); p.add_argument('--groups',type=Path); p.add_argument('--sign-metadata',type=Path); p.add_argument('--output',type=Path,required=True); p.add_argument('--limit',type=int,default=0,help='Limit provisional observations only; zero exports all')
    args=p.parse_args()
    if args.limit<0 or (args.limit and args.groups): p.error('--limit applies only to provisional exports')
    rows=c.read_csv(args.manifest)
    if not rows or not any(r.get('level')=='line' for r in rows): p.error('Expected MEH manifest with line and sign rows')
    obs=build(rows,c.read_csv(args.groups) if args.groups else None,c.read_csv(args.sign_metadata) if args.sign_metadata else None)
    total_observations=len(obs)
    if args.limit: obs=obs[:args.limit]
    args.output.mkdir(parents=True,exist_ok=False)
    path=args.output/'observations.jsonl'
    with path.open('x',encoding='utf-8') as out:
        for o in obs: out.write(json.dumps(o,ensure_ascii=False,allow_nan=False)+'\n')
    c.write_json(args.output/'audit.json',audit(rows,obs))
    with (args.output/'grouping_template.csv').open('x',newline='',encoding='utf-8') as out:
        fields=['dataset','annotation_sha256','record_index','line_index','observation_id','artefact_id','inscription_id','partition','reviewer','review_evidence','boxes_reviewed','metadata_json']
        w=csv.DictWriter(out,fieldnames=fields);w.writeheader()
        for r in rows:
            if r.get('level')=='line': w.writerow({k:r.get(k,'') for k in fields[:4]})
    with (args.output/'sign_metadata_template.csv').open('x',newline='',encoding='utf-8') as out:
        w=csv.DictWriter(out,fieldnames=['occurrence_id','symbol_name','metadata_json']);w.writeheader()
        for o in obs:
            for s in o['occurrences']: w.writerow({'occurrence_id':s['occurrence_id']})
    with (args.output/'relevance_template.csv').open('x',newline='',encoding='utf-8') as out:
        w=csv.DictWriter(out,fieldnames=['observation_id','parallel_group','reviewer','evidence']);w.writeheader()
        for o in obs:
            if o['geometry_eligible'] and o['partition']!='test':w.writerow({'observation_id':o['observation_id']})
    c.write_json(args.output/'manifest.json',{'schema_version':1,'source_manifest_sha256':c.sha(args.manifest),'grouping_sha256':c.sha(args.groups) if args.groups else None,'sign_metadata_sha256':c.sha(args.sign_metadata) if args.sign_metadata else None,'observations_sha256':c.sha(path),'implementation_sha256':c.sha(__file__),'training_approved':False,'available_observations':total_observations,'exported_observations':len(obs)})
    print(f'Exported {len(obs)} observations; see audit.json and grouping_template.csv',flush=True)


if __name__=='__main__': main()
