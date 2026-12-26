"""Produce review-linked metadata candidates and a new permission registry without changing live observations."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from pathlib import Path, PurePosixPath
import re

from . import mvp_pipeline as p

RELEASES = {
    'hhd-hebrew-v2': dict(filename='hhd_dataset.zip', licence='CC BY 4.0', published_md5='6ac8a27c73ece29e94269675305734e6', source_url='https://doi.org/10.5281/zenodo.6855441', attribution='Rabaev, Kurar Barakat, Churkin and El-Sana (2020), The HHD Dataset, ICFHR, pp. 228–233; Zenodo HHD_v0_2', notes='Exact v2 release states CC BY 4.0; older TC-11 v1 terms differ. Preserve attribution. No training approval.'),
    'urdu-handwriting': dict(filename='bg2sctsysf-1.zip', licence='CC BY 4.0', published_md5='d81d45255e48532864b5fdbc07a06e92', source_url='https://doi.org/10.5281/zenodo.7711168', attribution='Missen, Manzoor and Husnain (2023), Urdu Handwritten Text Dataset, Zenodo', notes='Exact Zenodo release states CC BY 4.0. Do not extract writer demographics or infer identity; local visual research only. No training approval.'),
    'persian-mphd': dict(filename='MPHD_v2.zip', licence='CC BY-NC-ND 4.0', published_md5='536a34e05a2d2165c94ae1210fdd107b', source_url='https://doi.org/10.5281/zenodo.23557640', attribution='Jampour et al. (2026), MPHD: Multi-purpose Persian Handwriting Dataset, v2, Zenodo', notes='Pending separate assessment of non-commercial and no-derivatives terms, privacy and crop/export scope. Do not auto-approve.'),
}
APPROVABLE = {'hhd-hebrew-v2', 'urdu-handwriting'}
SOURCE_FIELDS = {'style','material','region','period','site','chronology','source_document','document_component','gardiner_label','trade_routes','religion','culture','recording_institution','sign_id','script','language','date_start','date_end','artefact_id'}
MAYA_FIELDS = ('graph_no','sign_no','variant','source_image_id','source_image_url','translation','occurrence_count','artefact_ids','iconography_ids','concordance_ids','drawing_creator','drawing_license','catalog_name','catalog_url','source_snapshot_sha256')


def text_value(value):
    if isinstance(value, (str,int,float)) and not isinstance(value,bool):
        value=str(value).strip()
        if len(value)<=1000 and value.casefold() not in p.MISSING:
            return value
    return None


def candidates(row,item):
    result=[]
    def add(field,value,basis,locator):
        value=text_value(value)
        if value is not None:
            result.append(dict(field=field,value=value,basis=basis,locator=locator))
    source=row['path']; member=str(row.get('archive_member_or_row') or source); parts=PurePosixPath(member).parts; stem=PurePosixPath(member).stem; c=row['collection']
    locator=source+(' :: '+member if member!=source else '')
    for field,value in row.get('source_row_metadata',{}).items():
        if field in SOURCE_FIELDS: add(field,value,'SOURCE_RECORDED',locator+' :: source_row_metadata.'+field)
    for field,value in item.get('context',{}).items():
        if field in p.CONTEXT and item.get('contextEvidence'): add(field,value,'REVIEWER_RECORDED',item['contextEvidence'])
    add('script',row.get('source_script_hint'),'UNVERIFIED_SOURCE_HINT',locator)
    add('language',row.get('source_language_code'),'UNVERIFIED_SOURCE_HINT',locator)
    if item.get('scriptKey'): add('script',item['scriptKey'],'REVIEWER_RECORDED',item.get('evidence') or locator)
    def hint(field,value): add(field,value,'UNVERIFIED_PATH_HINT',locator)
    if len(parts)>=2:
        parent=parts[-2]
        if c=='devanagari-uci' and re.fullmatch(r'(?:character|digit)_\d+(?:_.+)?',parent): hint('source_class',parent)
        elif c in {'dzongkha-digits','hhd-hebrew-v2','bangla-small'} and parent.isdigit(): hint('source_class',parent)
        elif c=='cyrillic-uppercase' and re.fullmatch(r'[\w-]+',parent): hint('source_class',parent)
        elif c=='classical-hiragana' and len(parts)>=3:
            for field,value in [('unicode_base',parts[-3]),('unicode_variant',parent)]:
                if re.fullmatch(r'U\+[0-9A-Fa-f]{4,6}',value): hint(field,value)
            match=re.fullmatch(r'U\+[0-9A-Fa-f]{4,6}_(.+?)_\d+(?:_\d+)?_X\d+_Y\d+',stem)
            if match: hint('source_document',match.group(1))
        elif c=='hieratic-papyrus-dataverse' and len(parts)>=4:
            hint('source_document',parts[-2]);hint('region',parts[-3]);hint('facsimile_maker',parts[-4]);m=re.fullmatch(r'([A-Za-z]+\d+[A-Za-z]?)_\d+',stem)
            if m: hint('gardiner_label',m.group(1))
        elif c=='chinese-evolution':
            m=re.fullmatch(r'([^_]+)_([^_]+)_.+',stem)
            if m: hint('source_class',m.group(1));hint('style',m.group(2))
        elif c=='old-babylonian-signs':
            hint('sign_label',parent);m=re.fullmatch(r'(.+)_(?:front|back|left|right|top|bottom)_[a-f0-9]+_.+',stem)
            if m: hint('source_object',m.group(1))
        elif c=='indus-lipi':
            m=re.fullmatch(r'([A-Z]-\d+)(?:_.+)?',stem)
            if m: hint('source_object',m.group(1))
        elif c=='brahmigan' and stem.startswith('gen_'): hint('synthetic_candidate','true');hint('source_class',parent)
    return result


def maya_metadata(rows,root):
    import pyarrow.parquet as pq
    groups=defaultdict(list); found={}; errors=[]
    for row in rows:
        if row['collection']=='maya-twkm-huggingface' and row['kind']=='parquet': groups[row['path']].append(row)
    for relative,members in groups.items():
        try:
            path=p.ex.checked_path(root,relative)
            if {r['container_sha256'] for r in members}!={p.ex.digest(path)}: raise ValueError('Parquet fingerprint mismatch')
            parquet=pq.ParquetFile(path); schema=parquet.schema_arrow.names
            if not {'image','graph_no','drawing_creator','drawing_license'}<=set(schema): raise ValueError('Unexpected TWKM graph schema')
            wanted=defaultdict(list)
            for r in members: wanted[int(r['archive_member_or_row'])].append(r)
            position=0
            for batch in parquet.iter_batches(batch_size=16,columns=['image',*[f for f in MAYA_FIELDS if f in schema]]):
                for record in batch.to_pylist():
                    for r in wanted.pop(position,[]):
                        image=record['image']; image=image.get('bytes') if isinstance(image,dict) else image
                        if not isinstance(image,bytes) or hashlib.sha256(image).hexdigest()!=r['image_sha256']:
                            errors.append({'record_id':r['record_id'],'reason':'Image bytes do not match reviewed source'});continue
                        fields=[]
                        for field in MAYA_FIELDS:
                            value=record.get(field)
                            if isinstance(value,list):
                                if not value or not all(isinstance(v,(str,int)) for v in value): continue
                                value=[str(v) for v in value]
                            else: value=text_value(value)
                            if value is not None: fields.append({'field':field,'value':value,'basis':'SOURCE_RECORDED_CATALOGUE','locator':f'{relative} :: row {position} :: {field}'})
                        found[r['record_id']]=fields
                    position+=1
                    if not wanted: break
                if not wanted: break
            for remaining in wanted.values():
                errors.extend({'record_id':r['record_id'],'reason':'Catalogue row missing'} for r in remaining)
        except (OSError,ValueError,KeyError) as exc: errors.append({'source':relative,'reason':str(exc)})
    return found,errors


def expand_registry(registry, root, approve, reviewer):
    if set(approve)-APPROVABLE or (approve and not reviewer.strip()): raise ValueError('Only explicitly supported collections with a reviewer may be approved')
    results=[]; matched=set()
    for e in registry['entries']:
        release=RELEASES.get(e['collection'])
        if not release or PurePosixPath(e['path']).name!=release['filename']: continue
        if e['decision']=='APPROVED_LOCAL':
            results.append({'collection':e['collection'],'status':'EXISTING_APPROVAL_PRESERVED'});continue
        if e['decision']!='PENDING': continue
        e.update({k:v for k,v in release.items() if k!='filename'})
        if e['collection'] not in approve:
            results.append({'collection':e['collection'],'status':'TERMS_RECORDED_PENDING_OPERATOR'});continue
        matched.add(e['collection'])
        trial={**e,'decision':'APPROVED_LOCAL','approved_by':reviewer}
        try:
            if not p.verified_entry(trial,root): raise ValueError('Permission check failed')
        except (ValueError,OSError) as exc:
            results.append({'collection':e['collection'],'status':'CHECKSUM_OR_SOURCE_BLOCKED','reason':str(exc)});continue
        e.update(trial);results.append({'collection':e['collection'],'status':'APPROVED_LOCAL'})
    for c in set(approve)-matched:
        if not any(e['collection']==c and e['decision']=='APPROVED_LOCAL' for e in registry['entries']): results.append({'collection':c,'status':'NO_MATCHING_SOURCE'})
    return results


def find_registry(exp,pack):
    for directory in sorted(exp.glob('mvp-workflow-*'),reverse=True):
        file=directory/'workflow.json'
        if not file.is_file(): continue
        try:
            stage=p.read(file).get('stages',{}).get('effective-registry',{})
            name=str(stage.get('path','')).replace('\\','/').split('/')[-1]
            if stage.get('status')=='READY' and re.fullmatch(r'licence-registry-[\w-]+\.json',name) and (directory/name).is_file(): return directory/name
        except (OSError,ValueError): continue
    for name in ('licence-registry-approved.json','licence-registry.json'):
        if (pack/name).is_file(): return pack/name
    raise ValueError('No existing permission registry found; specify --registry')


def run(pack,root,registry_path,output,approve=(),reviewer='',read_maya=False):
    pack=Path(pack);root=Path(root).resolve(strict=True); output=Path(output)
    manifest=pack/'manifest.json'; reviews=pack/'reviews.json'; review,pairs=p.joined(manifest,reviews); registry=p.read(registry_path)
    if registry['manifestSha256']!=review['manifestSha256']: raise ValueError('Permission registry belongs to another manifest')
    output=p.fresh(output,root,pack); records=[]; coverage=defaultdict(Counter); conflicts=[]
    maya,source_errors=maya_metadata([r for r,i in pairs if i['decision']=='SINGLE_SIGN'],root) if read_maya else ({},[])
    for row,item in pairs:
        if item['decision']!='SINGLE_SIGN':continue
        assertions=candidates(row,item)+maya.get(row['record_id'],[]); groups=defaultdict(set)
        for a in assertions: groups[a['field']].add(str(a['value']))
        for field,values in groups.items():
            if len(values)>1: conflicts.append({'record_id':row['record_id'],'field':field,'values':sorted(values)})
        for key in {(a['basis'],a['field']) for a in assertions}: coverage[key[0]][key[1]]+=1
        records.append({'record_id':row['record_id'],'collection':row['collection'],'source_sha256':row['image_sha256'],'assertions':assertions,'training_approved':False})
    approvals=expand_registry(registry,root,approve,reviewer)
    p.write(output/'licence-registry-next.json',registry)
    p.write(output/'metadata-candidates.json',records);p.write(output/'conflicts.json',conflicts);p.write(output/'source-errors.json',source_errors)
    report={'status':'METADATA_RIGHTS_CANDIDATES','records':len(records),'manifest_sha256':review['manifestSha256'],'reviews_sha256':p.ex.digest(reviews),'input_registry_sha256':p.ex.digest(registry_path),'coverage':{k:dict(v) for k,v in coverage.items()},'issues':len(conflicts)+len(source_errors),'maya_rows_recovered':len(maya),'approvals':approvals,'training_approved':False,'notes':['Path hints are not verified historical facts and are not imported automatically. Conflicting values are retained. Existing observation revisions and active workflow inputs are unchanged. Optional TWKM graph rows are linked by exact container and image bytes; linked artefact IDs are not facts about an isolated catalogue drawing. No full cross-table catalogue joins performed.']}
    p.write(output/'summary.json',report);return report


def main():
    import json
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--experiments',type=Path,default=Path('research/experiments'));parser.add_argument('--root',type=Path,default=Path('research/datasets'));parser.add_argument('--pack',type=Path);parser.add_argument('--registry',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--approve',action='append',default=[]);parser.add_argument('--reviewer',default='');parser.add_argument('--read-maya',action='store_true');a=parser.parse_args()
    exp=a.experiments.resolve(strict=True);pack=a.pack or next(iter(sorted(exp.glob('multiscript-review-*'),reverse=True)),None)
    if pack is None: parser.error('No prepared review queue')
    registry=a.registry or find_registry(exp,pack);output=a.output or exp/('metadata-rights-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f'))
    print(json.dumps(run(pack,a.root,registry,output,a.approve,a.reviewer,a.read_maya),indent=2));print('Next registry:',output/'licence-registry-next.json')


if __name__=='__main__': main()
