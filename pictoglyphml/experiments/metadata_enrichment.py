"""Evidence-led enrichment of immutable PictoGlyph observation exports."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from . import observations as o
from . import research_common as c

MEH_SOURCE = 'https://github.com/imak-ai-lab/egyptian-hieroglyph-datasets/blob/main/MEH/README.md'
UNICODE_SOURCE = 'https://www.unicode.org/reports/tr57/tr57-5.html'
CODE = re.compile(r'([A-IK-Z]|AA)(\d{1,3})([A-Z]?)', re.I)
INVENTORY_ROOTS = ('context', 'trade', 'scripts/pharalex-reference', 'scripts/egyptian-meh', 'scripts/egyptian-mummy', 'manifests/met-catalogue', 'manifests/met-catalogue-v2', 'met-pilot', 'iiif', 'ancient-batch3/manual-downloads', 'translation_keys')
MISSING = {'', 'unknown', 'n/a', 'not recorded', 'none', 'null', 'nan', 'unidentified'}


def clean(value):
    value = str(value or '').strip()
    return value if value.lower() not in MISSING else None


def assertion(value, source, **extra):
    return dict(value=value, status='SOURCE_RECORDED', source=source, **extra)


def canonical(code):
    match = CODE.fullmatch(code.strip())
    if not match:
        return None
    category, number, suffix = match.groups()
    return category.upper() + str(int(number)) + suffix.upper()


def unicode_member(root, name):
    base = root / 'context/unicode-ucd-17'
    files = sorted(p for p in (base / 'extracted').rglob(name) if p.is_file())
    if len(files) > 1:
        raise ValueError(f'Multiple extracted copies of {name}: {files}')
    if files:
        raw = files[0].read_bytes()
        return raw, str(files[0]), hashlib.sha256(raw).hexdigest()
    archive = base / 'UCD.zip'
    if archive.is_file():
        with zipfile.ZipFile(archive) as z:
            members = [m for m in z.infolist() if Path(m.filename).name == name and not m.is_dir()]
            if len(members) > 1:
                raise ValueError(f'Multiple ZIP members named {name}')
            if members:
                if members[0].file_size > 64 * 1024 * 1024:
                    raise ValueError(f'Unexpectedly large {name}')
                raw = z.read(members[0])
                return raw, f'{archive}!/{members[0].filename}', hashlib.sha256(raw).hexdigest()
    return None, None, None


class UnicodeCatalogue:
    def __init__(self, root):
        self.index = defaultdict(list)
        self.properties = defaultdict(dict)
        self.sources = {}
        raw, path, sha = unicode_member(root, 'UnicodeData.txt')
        if raw is not None:
            self.sources['UnicodeData'] = dict(path=path, sha256=sha)
            for line in raw.decode('utf-8-sig').splitlines():
                fields = line.split(';')
                if len(fields) < 2:
                    continue
                cp, name = fields[:2]
                if not 0x13000 <= int(cp, 16) <= 0x1342F or not name.startswith('EGYPTIAN HIEROGLYPH '):
                    continue
                key = canonical(name.removeprefix('EGYPTIAN HIEROGLYPH '))
                if key:
                    self.index[key].append((cp.upper(), name))
        raw, path, sha = unicode_member(root, 'Unikemet.txt')
        if raw is not None:
            self.sources['Unikemet'] = dict(path=path, sha256=sha)
            for line in raw.decode('utf-8-sig').splitlines():
                if not line.strip() or line.startswith('#'):
                    continue
                cp, field, value = line.split('\t', 2)
                cp = cp.removeprefix('U+').upper()
                if field in self.properties[cp]:
                    raise ValueError(f'Duplicate Unikemet property: {cp} {field}')
                self.properties[cp][field] = value

    def match(self, label):
        key = canonical(label)
        candidates = self.index.get(key, [])
        if len(candidates) != 1:
            return None
        cp, name = candidates[0]
        props = self.properties.get(cp, {})
        data = dict(unicode_codepoint=f'U+{cp}', unicode_character=chr(int(cp, 16)), unicode_name=name, normalised_catalogue_key=key, source_label=label, match_method='UNIQUE_LEGACY_UNICODE_NAME', sources=self.sources, documentation=UNICODE_SOURCE)
        for field in ('kEH_Desc', 'kEH_Func', 'kEH_FVal', 'kEH_HG', 'kEH_JSesh', 'kEH_Cat', 'kEH_Core', 'kEH_UniK'):
            if field in props:
                data[field] = props[field]
        return data


def inventory(root):
    result = []
    suffixes = ('.csv', '.json', '.jsonl', '.json.gz', '.geojson', '.parquet', '.xml', '.tsv', '.txt', '.zip', '.md', '.pdf', '.sqlite', '.sqlite3')
    for relative in INVENTORY_ROOTS:
        directory = root / relative
        found = []
        if directory.is_dir():
            for p in directory.rglob('*'):
                if p.is_file() and not p.is_symlink() and (p.name.lower().endswith(suffixes) or 'readme' in p.name.lower()):
                    found.append({'path':str(p.relative_to(root)), 'bytes':p.stat().st_size})
        result.append({'source':relative, 'exists':directory.is_dir(), 'file_count':len(found), 'files':sorted(found, key=lambda v:v['path'])[:500], 'listing_truncated':len(found)>500})
    return result


def add(meta, key, value, scope, conflicts, changes):
    current = meta.get(key)
    if current and current.get('status') != 'NOT_RECORDED':
        if current.get('value') != value.get('value'):
            conflicts.append(dict(scope=scope, field=key, existing=current, proposed=value))
        return
    if current == value:
        return
    meta[key] = value
    changes[f'{scope.split(":",1)[0]}:{key}'] += 1


def read_assertions(path, observations):
    if path is None:
        return []
    ids = {'observation':{r['observation_id'] for r in observations}, 'occurrence':{s['occurrence_id'] for r in observations for s in r['occurrences']}}
    result, seen = [], set()
    for row in c.read_csv(path):
        scope, key, field = (row.get(k, '').strip() for k in ('scope','record_id','field'))
        if not scope and not key and not field:
            continue
        if not row.get('value_json','').strip() and not row.get('source','').strip():
            continue
        if scope not in ids or key not in ids[scope] or field not in o.FIELDS:
            raise ValueError(f'Unknown assertion target or field: {scope} {key} {field}')
        if (scope,key,field) in seen:
            raise ValueError(f'Duplicate assertion: {scope} {key} {field}')
        seen.add((scope,key,field))
        reviewer, source = (row.get(k,'').strip() for k in ('reviewer','source'))
        if not reviewer or not source or row.get('status') not in ('VERIFIED','SOURCE_RECORDED','UNCERTAIN','NOT_APPLICABLE'):
            raise ValueError('Manual assertions require reviewer, source and explicit evidence status')
        val = json.loads(row['value_json'])
        if row['status'] != 'NOT_APPLICABLE':
            if field in o.NUMERIC:
                if type(val) not in (int,float) or not math.isfinite(val) or field=='latitude' and not -90<=val<=90 or field=='longitude' and not -180<=val<=180:
                    raise ValueError(f'Invalid numeric value: {field}')
            elif not isinstance(val,str) or not clean(val):
                raise ValueError(f'Invalid text value: {field}')
        a = dict(value=val,source=source,status=row['status'],reviewer=reviewer)
        o.metadata({field:a})
        result.append((scope,key,field,a))
    return result


def met_links(path, observations, catalogue):
    if path is None:
        return {}, {}
    ids = {r['observation_id']:r for r in observations}
    links = {}
    for row in c.read_csv(path):
        oid = row.get('observation_id','').strip()
        mid = row.get('met_object_id','').strip()
        if not mid:
            continue
        if oid not in ids or oid in links or not re.fullmatch('[1-9][0-9]*',mid) or row.get('match_status') != 'REVIEWED' or not clean(row.get('reviewer')) or not clean(row.get('evidence')) or row.get('image_sha256') != ids[oid]['source_image']['image_sha256']:
            raise ValueError(f'Invalid reviewed MET link: {oid}')
        links[oid] = dict(row)
    if not links:
        return {}, {}
    if catalogue is None or not catalogue.is_file():
        raise ValueError('Reviewed MET links require --met-catalogue')
    wanted = {r['met_object_id'] for r in links.values()}
    records = {}
    with catalogue.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if 'Object ID' not in (reader.fieldnames or []):
            raise ValueError('Expected MET Object ID column')
        for row in reader:
            key = row['Object ID'].strip()
            if key in wanted:
                if key in records:
                    raise ValueError(f'Duplicate MET object ID: {key}')
                records[key] = row
    if wanted != set(records):
        raise ValueError(f'MET IDs not found: {sorted(wanted-set(records))}')
    source_hash = c.sha(catalogue)
    return links, {key:dict(row=row, sha256=source_hash,path=str(catalogue)) for key,row in records.items()}


def enrich(observations, catalogue, manual=(), links=None, met=None):
    result = copy.deepcopy(observations)
    changes, unresolved, conflicts = Counter(), Counter(), []
    by_obs = {r['observation_id']:r for r in result}
    by_sign = {s['occurrence_id']:s for r in result for s in r['occurrences']}
    for obs in result:
        scope = 'observation:'+obs['observation_id']
        if obs['partition'] == 'test':
            continue
        meta = obs['metadata']
        lines = obs['source_lines']
        if obs['source_image']['dataset']=='MEH' and any(s['source_assertion'].get('source_label')=='Hieroglyph' for s in obs['occurrences']):
            add(meta,'script',assertion('Egyptian hieroglyphic',MEH_SOURCE,scope='source annotation category',method='dataset documentation and explicit Hieroglyph annotation; not original artefact authentication'),scope,conflicts,changes)
        for key, source_field in [('source_line_type','source_label'),('source_reading_direction','direction')]:
            vals = sorted({v for line in lines if (v:=clean(line.get(source_field)) )})
            if vals and obs['source_image']['dataset']=='MEH':
                add(meta,key,assertion(vals[0] if len(vals)==1 else vals,MEH_SOURCE,scope='source annotation',annotation_sha256=sorted({line['annotation_sha256'] for line in lines})),scope,conflicts,changes)
        if obs['observation_id'] in (links or {}):
            link=links[obs['observation_id']]; record=met[link['met_object_id']]; row=record['row']
            src='https://www.metmuseum.org/art/collection/search/'+link['met_object_id']
            extra=dict(match_evidence=link['evidence'],reviewer=link['reviewer'],catalogue_sha256=record['sha256'],catalogue_path=record['path'],scope='linked catalogue object')
            add(meta,'met_catalogue_object',assertion({'object_id':link['met_object_id'],'record':row},src,**extra),scope,conflicts,changes)
            for key,column in [('material','Medium'),('culture','Culture'),('period','Period')]:
                if (v:=clean(row.get(column))):
                    add(meta,key,assertion(v,src,source_field=column,**extra),scope,conflicts,changes)
            if clean(row.get('Object Date')):
                try:
                    start,end=int(row['Object Begin Date']),int(row['Object End Date'])
                    if start and end and start<=end:
                        for key,v in [('date_from',start),('date_to',end)]:
                            add(meta,key,assertion(v,src,source_field='Object Begin/End Date',date_convention='MET source year values, unchanged',**extra),scope,conflicts,changes)
                except (ValueError,KeyError,TypeError):
                    pass
        for sign in obs['occurrences']:
            scope_s='occurrence:'+sign['occurrence_id']; sm=sign['metadata']; raw=clean(sign['source_assertion'].get('gardiner'))
            if not raw:
                unresolved['<missing>']+=1
                continue
            # Match only a complete, unqualified code; never silently remove damage/uncertainty markers.
            match=catalogue.match(raw) if sign.get('identity_status')=='SOURCE_PROVIDED_UNVERIFIED' and sign.get('catalogue_code')==f'Gardiner:{raw}' and sign['source_assertion'].get('status')=='SOURCE_PROVIDED_UNVERIFIED' else None
            if match:
                add(sm,'catalogue_reference',assertion(match,UNICODE_SOURCE,scope='abstract catalogue sign, conditional on unverified source identity'),scope_s,conflicts,changes)
                description=match.get('kEH_Desc')
                if description and not sign.get('symbol_name') and sm['catalogue_reference'].get('value')==match:
                    sign['symbol_name']=description
                    changes['occurrence:symbol_name']+=1
            else:
                unresolved[raw]+=1
                if obs['source_image']['dataset']=='MEH' and ('*' in raw or '?' in raw):
                    add(sm,'source_label_qualifier',assertion(raw,MEH_SOURCE,scope='raw source label; qualifier meaning not independently established'),scope_s,conflicts,changes)
    test_signs = {s['occurrence_id'] for r in result if r['partition']=='test' for s in r['occurrences']}
    for scope,key,field,a in manual:
        target=(by_obs if scope=='observation' else by_sign)[key]
        if scope=='observation' and target['partition']=='test' or scope=='occurrence' and key in test_signs:
            raise ValueError('Test partition enrichment is reserved; use a separate frozen release procedure')
        add(target['metadata'],field,a,scope+':'+key,conflicts,changes)
    for obs in result:
        obs['revision_sha256']=o.digest({k:v for k,v in obs.items() if k!='revision_sha256'})
    o.audit_partitions(result)
    linked_partitions = {}
    for obs in result:
        meta = obs['metadata']
        linked = meta.get('met_catalogue_object', {}).get('value', {})
        if isinstance(linked, dict) and linked.get('object_id') and obs['partition'] != 'unassigned':
            key = str(linked['object_id'])
            if linked_partitions.setdefault(key, obs['partition']) != obs['partition']:
                raise ValueError(f'Linked MET object crosses partitions: {key}')
        lo, hi = (meta.get(f, {}).get('value') for f in ('date_from','date_to'))
        if type(lo) in (int,float) and type(hi) in (int,float) and lo > hi:
            raise ValueError(f'Reversed date range: {obs["observation_id"]}')
    return result,dict(changes=dict(changes),unresolved_catalogue_labels=dict(unresolved),conflicts=conflicts)


def coverage(records):
    return {key:dict(Counter(o.status(r['metadata'],key) for r in records)) for key in o.FIELDS}


def audit(observations):
    signs=[s for r in observations for s in r['occurrences']]
    return dict(observations=len(observations),occurrences=len(signs),geometry_eligible=sum(r['geometry_eligible'] for r in observations),grouping_statuses=dict(Counter(r['grouping_status'] for r in observations)),observation_metadata_coverage=coverage(observations),occurrence_metadata_coverage=coverage(signs),symbol_names_present=sum(bool(s['symbol_name']) for s in signs),catalogue_references_present=sum('catalogue_reference' in s['metadata'] for s in signs),distinct_pages=len({r['source_image']['image_sha256'] for r in observations}),artefact_ids_present=sum(bool(r['artefact_id']) for r in observations))


def csv_out(path, fields, rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def comparable(obs):
    value=copy.deepcopy(obs)
    value.pop('revision_sha256');value.pop('metadata')
    for s in value['occurrences']:
        s.pop('metadata');s.pop('symbol_name')
    return value


def rebind(old_export, new_export, old_embeddings, output):
    from pictoglyphml.embeddings import observation_embeddings as e
    old,_=o.load_export(old_export); new,manifest=o.load_export(new_export)
    if {r['observation_id']:comparable(r) for r in old}!={r['observation_id']:comparable(r) for r in new}:
        raise ValueError('Non-metadata observation changes: cannot reuse image vectors')
    _,_,profile=e.load(old_embeddings,old_export)
    revisions={r['observation_id']:r['revision_sha256'] for r in new}
    owners={s['occurrence_id']:r['observation_id'] for r in old for s in r['occurrences']}
    for line in (old_embeddings/'crop_evidence.jsonl').read_text().splitlines():
        r=json.loads(line)
        if owners.get(r['occurrence_id']) != r['observation_id']:
            raise ValueError('Crop evidence observation ID mismatch')
    output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(old_embeddings/'sign_vectors.npz',output/'sign_vectors.npz')
    with (old_embeddings/'crop_evidence.jsonl').open(encoding='utf-8') as src,(output/'crop_evidence.jsonl').open('x',encoding='utf-8') as dst:
        for line in src:
            r=json.loads(line);r['observation_revision']=revisions[r['observation_id']];dst.write(json.dumps(r)+'\n')
    updated=dict(profile,observations_sha256=manifest['observations_sha256'],vectors_sha256=c.sha(output/'sign_vectors.npz'),evidence_sha256=c.sha(output/'crop_evidence.jsonl'),rebound_from_profile_sha256=c.sha(old_embeddings/'embedding_profile.json'),rebind_implementation_sha256=c.sha(__file__),rebind_method='identical non-metadata observation content; original vectors copied unchanged')
    c.write_json(output/'embedding_profile.json',updated)
    e.load(output,new_export)
    return updated['vectors_sha256']


def run(root, source, output, assertions=None, reviewed_met=None, met_catalogue=None):
    if output.resolve().is_relative_to(root.resolve()) or output.resolve().is_relative_to(source.resolve()):
        raise ValueError('Use a new experiment directory outside source data and original export')
    if output.exists():
        raise FileExistsError(output)
    obs,manifest=o.load_export(source)
    catalogue=UnicodeCatalogue(root)
    manual=read_assertions(assertions,obs)
    links,met=met_links(reviewed_met,obs,met_catalogue)
    if any(r['partition']=='test' and r['observation_id'] in links for r in obs):
        raise ValueError('Test partition enrichment reserved')
    new,details=enrich(obs,catalogue,manual,links,met)
    output.mkdir(parents=True,exist_ok=False)
    with (output/'observations.jsonl').open('x',encoding='utf-8') as f:
        for r in new:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    report=dict(before=audit(obs),after=audit(new),**details,unicode_sources=catalogue.sources,training_approved=False,notes=['Catalogue matches enrich abstract sign descriptions, not verified occurrence identity.','No inferred historical dates, materials, locations or trade routes.','Script assertion is dataset annotation scope, not historical language or artefact identity.','Missing context remains missing. Existing conflicting assertions are preserved.','Test observations are unchanged.'])
    c.write_json(output/'audit.json',report)
    c.write_json(output/'source_inventory.json',inventory(root))
    c.write_json(output/'manifest.json',dict(manifest,observations_sha256=c.sha(output/'observations.jsonl'),parent_observations_sha256=manifest['observations_sha256'],parent_manifest_sha256=c.sha(source/'manifest.json'),enrichment_implementation_sha256=c.sha(__file__),enrichment_assertions_sha256=c.sha(assertions) if assertions else None,met_links_sha256=c.sha(reviewed_met) if reviewed_met else None,metadata_source_hashes=catalogue.sources,training_approved=False))
    for name in ('grouping_template.csv','relevance_template.csv'):
        if (source/name).is_file():shutil.copyfile(source/name,output/name)
    csv_out(output/'sign_metadata_template.csv',['occurrence_id','symbol_name','metadata_json'],({'occurrence_id':s['occurrence_id'],'symbol_name':s['symbol_name'] or '', 'metadata_json':json.dumps(s['metadata'],ensure_ascii=False)} for r in new for s in r['occurrences']))
    csv_out(output/'met_links_template.csv',['observation_id','image_sha256','image_path','met_object_id','match_status','reviewer','evidence'],({'observation_id':r['observation_id'],'image_sha256':r['source_image']['image_sha256'],'image_path':r['source_image']['image_path']} for r in new if r['partition']!='test'))
    csv_out(output/'assertions_template.csv',['scope','record_id','field','value_json','status','source','reviewer'],({'scope':'observation','record_id':r['observation_id'],'field':field} for r in new if r['partition']!='test' for field in o.FIELDS if o.status(r['metadata'],field)=='NOT_RECORDED'))
    csv_out(output/'unresolved_catalogue_labels.csv',['source_label','count'],({'source_label':k,'count':v} for k,v in sorted(details['unresolved_catalogue_labels'].items(),key=lambda item:(-item[1],item[0]))))
    o.load_export(output)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--observations',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--assertions',type=Path);p.add_argument('--reviewed-met',type=Path);p.add_argument('--met-catalogue',type=Path)
    p.add_argument('--embeddings',type=Path);p.add_argument('--embedding-output',type=Path)
    a=p.parse_args()
    if bool(a.embeddings)!=bool(a.embedding_output):p.error('--embeddings and --embedding-output must be supplied together')
    if a.embedding_output and (a.embedding_output.exists() or a.embedding_output.resolve().is_relative_to(a.root.resolve()) or a.embedding_output.resolve().is_relative_to(a.observations.resolve()) or a.embedding_output.resolve().is_relative_to(a.output.resolve()) or a.output.resolve().is_relative_to(a.embedding_output.resolve())):p.error('Choose an independent new embedding output directory')
    report=run(a.root,a.observations,a.output,a.assertions,a.reviewed_met,a.met_catalogue)
    print(json.dumps({'observations':report['after']['observations'],'occurrences':report['after']['occurrences'],'symbol_names_before':report['before']['symbol_names_present'],'symbol_names_after':report['after']['symbol_names_present'],'catalogue_references_after':report['after']['catalogue_references_present'],'changes':report['changes'],'unresolved_labels':len(report['unresolved_catalogue_labels']),'unicode_sources':report['unicode_sources']},indent=2),flush=True)
    print(f'Enriched export: {a.output}; conflicts: {len(report["conflicts"])}',flush=True)
    if a.embeddings:
        print('Reusing unchanged vectors; SHA-256:',rebind(a.observations,a.output,a.embeddings,a.embedding_output),flush=True)


if __name__=='__main__':main()
