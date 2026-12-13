"""Extend catalogue evidence and assess contextual source readiness without approving training data."""
from __future__ import annotations

import argparse
import copy
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from . import pg_metadata_enrichment as m
from . import pg_observations as o
from . import pg_research_common as c


class PharaLexCatalogue:
    def __init__(self, path):
        self.path = path
        self.sha256 = c.sha(path)
        rows = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(rows, list) or not rows or any(not isinstance(r, dict) or not isinstance(r.get('code'), str) for r in rows):
            raise ValueError('Expected PharaLex glyphs.json list of records with code')
        self.count = len(rows)
        self.index = defaultdict(list)
        for row in rows:
            key = m.canonical(row['code'])
            if key:
                self.index[key].append(row)
        self.sources_md = path.parent.parent.parent / 'SOURCES.md'
        self.sources_sha256 = c.sha(self.sources_md) if self.sources_md.is_file() else None

    def match(self, raw):
        key = m.canonical(raw)
        candidates = self.index.get(key, [])
        return candidates[0] if len(candidates) == 1 else None

    def evidence(self, row):
        return {'record': row, 'source_path': str(self.path), 'source_sha256': self.sha256, 'source_attribution_file': str(self.sources_md) if self.sources_md.is_file() else None, 'source_attribution_sha256': self.sources_sha256, 'match_method': 'UNIQUE_COMPLETE_CATALOGUE_CODE', 'scope': 'abstract catalogue sign; conditional on source identity; aggregated evidence, not independent confirmation'}


def extend(records, catalogue):
    result = copy.deepcopy(records)
    changes, unresolved, conflicts = Counter(), Counter(), []
    for obs in result:
        if obs['partition'] == 'test':
            continue
        if obs['source_image']['dataset'] != 'MEH':
            continue
        for sign in obs['occurrences']:
            raw = m.clean(sign['source_assertion'].get('gardiner'))
            if not raw or sign['identity_status'] != 'SOURCE_PROVIDED_UNVERIFIED' or sign['catalogue_code'] != f'Gardiner:{raw}' or sign['source_assertion'].get('status') != 'SOURCE_PROVIDED_UNVERIFIED':
                unresolved[raw or '<missing>'] += 1
                continue
            row = catalogue.match(raw)
            if row is None:
                unresolved[raw] += 1
                continue
            meta = sign['metadata']
            previous = meta.get('catalogue_reference', {}).get('value', {})
            previous_unicode = previous.get('unicode_character') if isinstance(previous, dict) else None
            if previous_unicode and row.get('unicode') and previous_unicode != row['unicode']:
                conflicts.append({'occurrence_id': sign['occurrence_id'], 'field': 'unicode', 'existing': previous_unicode, 'proposed': row['unicode'], 'source_label': raw})
                unresolved[raw] += 1
                continue
            evidence = catalogue.evidence(row)
            a = m.assertion(evidence, str(catalogue.path), scope='abstract catalogue sign only')
            m.add(meta, 'pharalex_reference', a, 'occurrence:'+sign['occurrence_id'], conflicts, changes)
            name = row.get('signName')
            if isinstance(name, str) and name.strip() and not sign.get('symbol_name') and meta.get('pharalex_reference') == a:
                sign['symbol_name'] = name.strip()
                changes['occurrence:symbol_name'] += 1
        obs['revision_sha256'] = o.digest({k:v for k,v in obs.items() if k != 'revision_sha256'})
    o.audit_partitions(result)
    return result, {'changes': dict(changes), 'unresolved_pharalex_labels': dict(unresolved), 'conflicts': conflicts}


def coverage(records):
    signs = [s for r in records for s in r['occurrences']]
    return dict(m.audit(records), pharalex_references_present=sum('pharalex_reference' in s['metadata'] for s in signs), any_catalogue_reference_present=sum(any(k in s['metadata'] for k in ('catalogue_reference','pharalex_reference')) for s in signs))


def jsonl(path):
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def shape(data):
    if isinstance(data, list):
        first = data[0] if data else None
        return {'type':'list','count':len(data),'first_record':first,'record_keys':sorted(first) if isinstance(first,dict) else None}
    if isinstance(data, dict):
        key = next(iter(data), None)
        first = data[key] if key is not None else None
        return {'type':'dict','count':len(data),'first_key':key,'first_value':first,'record_keys':sorted(first) if isinstance(first,dict) else None}
    return {'type':type(data).__name__}


def museum_audit(root, output):
    path = root/'manifests/met-catalogue-v2/met-candidates.jsonl'
    counts, departments = Counter(), Counter()
    candidates = []
    if path.is_file():
        for record in jsonl(path):
            counts['all_candidates'] += 1
            meta = record.get('metadata', {})
            dept = meta.get('Department') or '<missing>'
            departments[dept] += 1
            if dept != 'Egyptian Art':
                continue
            counts['egyptian_department'] += 1
            if record.get('publicDomainReportedByCsv') is True:
                counts['egyptian_public_domain_reported'] += 1
                candidates.append({'object_id':record.get('objectId'),'accession':meta.get('Object Number'),'title':meta.get('Title'),'date':meta.get('Object Date'),'material':meta.get('Medium'),'culture':meta.get('Culture'),'period':meta.get('Period'),'object_url':record.get('objectUrl'),'image_availability':record.get('imageAvailability'),'status':'CANDIDATE_ONLY','training_approved':False})
    fields = ['object_id','accession','title','date','material','culture','period','object_url','image_availability','status','training_approved']
    m.csv_out(output/'met_egyptian_review.csv',fields,candidates)
    return {'path':str(path),'exists':path.is_file(),'sha256':c.sha(path) if path.is_file() else None,'counts':dict(counts),'departments':dict(departments),'note':'Department and public-domain flag are screening criteria only; no inscription or local image association established.'}


def source_audit(root, exp, output):
    mummy = root/'scripts/egyptian-mummy/extracted/MuMMy'
    labels = []
    for path in sorted(mummy.glob('*/labels/*_labels.json')):
        labels.append({'path':str(path),'sha256':c.sha(path),**shape(json.loads(path.read_text(encoding='utf-8-sig')))})
    # This diagnostic intentionally records source schemas without guessing image/label joins.
    fitz = root/'iiif/fitzwilliam-nakhtefmut-e100-1896'
    manifest_path = fitz/'manifest.json'
    fitz_record = {'exists':manifest_path.is_file(),'training_approved':False,'status':'RIGHTS_AND_IMAGE_ASSOCIATION_REVIEW_REQUIRED'}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        fitz_record.update(manifest_id=manifest.get('@id'),manifest_sha256=c.sha(manifest_path),licence=manifest.get('license'),description=manifest.get('description'),canvases=[{'id':canvas.get('@id'),'width':canvas.get('width'),'height':canvas.get('height'),'images':[a.get('resource',{}).get('@id') for a in canvas.get('images',[])]} for seq in manifest.get('sequences',[]) for canvas in seq.get('canvases',[])])
        source = fitz/'source.jpg'
        if source.is_file():
            fitz_record['local_image_sha256'] = c.sha(source)
            fitz_record['local_image_path'] = str(source)
    multi = exp/'multiscript-catalogue-v1/observations.jsonl'
    multi_counts = defaultdict(Counter)
    if multi.is_file():
        for r in jsonl(multi):
            group = multi_counts[r.get('namespace','<missing>')]
            group['records'] += 1
            group['with_artefact_ids'] += bool(r.get('artefact_ids'))
            group['with_local_image_hash'] += bool(r.get('image_sha256'))
            group['with_declared_image_hash'] += bool(r.get('source_declared_image_sha256'))
            group['training_approved'] += r.get('trainingDataApproved') is True
    return {'met':museum_audit(root,output),'fitzwilliam':fitz_record,'mummy_label_schemas':labels,'multiscript':{'path':str(multi),'sha256':c.sha(multi) if multi.is_file() else None,'counts_by_namespace':{k:dict(v) for k,v in multi_counts.items()}},'training_approved':False}


def run(root, exp, source, output, pharalex):
    if output.exists() or output.resolve().is_relative_to(root.resolve()) or output.resolve().is_relative_to(source.resolve()):
        raise ValueError('Choose a new experiment output outside original data and export')
    records, manifest = o.load_export(source)
    catalogue = PharaLexCatalogue(pharalex)
    new, details = extend(records,catalogue)
    output.mkdir(parents=True,exist_ok=False)
    with (output/'observations.jsonl').open('x',encoding='utf-8') as stream:
        for r in new:
            stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    report = {'before':coverage(records),'after':coverage(new),**details,'pharalex_entries':catalogue.count,'pharalex_sha256':catalogue.sha256,'training_approved':False}
    c.write_json(output/'audit.json',report)
    c.write_json(output/'manifest.json',dict(manifest,observations_sha256=c.sha(output/'observations.jsonl'),parent_observations_sha256=manifest['observations_sha256'],parent_manifest_sha256=c.sha(source/'manifest.json'),pharalex_sha256=catalogue.sha256,context_sources_implementation_sha256=c.sha(__file__),training_approved=False))
    for name in ('grouping_template.csv','relevance_template.csv','assertions_template.csv','met_links_template.csv','source_inventory.json'):
        if (source/name).is_file():
            shutil.copyfile(source/name,output/name)
    m.csv_out(output/'sign_metadata_template.csv',['occurrence_id','symbol_name','metadata_json'],({'occurrence_id':s['occurrence_id'],'symbol_name':s['symbol_name'] or '', 'metadata_json':json.dumps(s['metadata'],ensure_ascii=False)} for r in new for s in r['occurrences']))
    m.csv_out(output/'unresolved_pharalex_labels.csv',['source_label','count'],({'source_label':k,'count':v} for k,v in sorted(details['unresolved_pharalex_labels'].items(),key=lambda kv:(-kv[1],kv[0]))))
    pages = defaultdict(list)
    for r in new:
        if r['partition'] != 'test':
            pages[r['source_image']['image_sha256']].append(r)
    m.csv_out(output/'page_review.csv',['image_sha256','image_path','observation_count','sign_count','observation_ids','artefact_id','evidence','reviewer'],({'image_sha256':key,'image_path':rows[0]['source_image']['image_path'],'observation_count':len(rows),'sign_count':sum(len(r['occurrences']) for r in rows),'observation_ids':json.dumps([r['observation_id'] for r in rows])} for key,rows in sorted(pages.items())))
    c.write_json(output/'source_readiness.json',source_audit(root,exp,output))
    o.load_export(output)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('root','experiments','observations','output'):
        p.add_argument('--'+arg,type=Path,required=True)
    for arg in ('pharalex','embeddings','embedding-output'):
        p.add_argument('--'+arg,type=Path)
    a = p.parse_args()
    if bool(a.embeddings) != bool(a.embedding_output):
        p.error('Supply both embedding paths or neither')
    if a.embedding_output and (a.embedding_output.exists() or any(a.embedding_output.resolve().is_relative_to(x.resolve()) for x in (a.root,a.observations,a.output)) or a.output.resolve().is_relative_to(a.embedding_output.resolve())):
        p.error('Choose an independent new embedding output')
    paths = sorted((a.root/'scripts/pharalex-reference').rglob('glyphs.json')) if a.pharalex is None else [a.pharalex]
    if len(paths) != 1:
        p.error('Expected one glyphs.json; provide --pharalex explicitly')
    report = run(a.root,a.experiments,a.observations,a.output,paths[0])
    print(json.dumps({'before_names':report['before']['symbol_names_present'],'after_names':report['after']['symbol_names_present'],'pharalex_references':report['after']['pharalex_references_present'],'any_catalogue_reference':report['after']['any_catalogue_reference_present'],'changes':report['changes'],'conflicts':len(report['conflicts'])},indent=2),flush=True)
    if a.embeddings:
        print('Reused vectors:',m.rebind(a.observations,a.output,a.embeddings,a.embedding_output),flush=True)
    print('See',a.output/'source_readiness.json',flush=True)


if __name__ == '__main__':
    main()
