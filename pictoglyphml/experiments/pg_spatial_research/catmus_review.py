from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from ..pg_extended_research.common import json_write, sha, verify
from ..pg_multimodal_lab.data import read_rows
from ..pg_multimodal_lab.phase2.datasets import approve, validate_catmus_development
from .library import json_strings

CARD='https://huggingface.co/datasets/CATMuS/medieval/tree/e11965909ba89dea89476f665fc4d8541b0bf7a1'
POLICIES={
    'paris':'https://gallica.bnf.fr/accueil/fr/html/conditions-dutilisation-de-gallica',
    'munich':'https://digitale-sammlungen.de/en/download-options',
    'leiden':'https://ask-a-librarian.universiteitleiden.nl/special-collections/faq/193743',
    'salamanca':'https://bibliotecahistorica.usal.es/biblioteca-digital-repositorio-gredos/',
}


def stream(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def audit(args):
    staged=args.staged.resolve()
    output=args.output.resolve()
    if output.is_relative_to(staged):
        raise ValueError('Review must be separate from staged data')
    stage=json.loads((staged/'staging.json').read_text())
    manifest=staged/'manifest-staged.csv'
    verify(manifest,stage['manifest_sha256'])
    if stage['source']['kind']!='catmus' or stage['source']['publisher_test_used'] is not False:
        raise ValueError('Unexpected dataset provenance')
    rows=read_rows(manifest)
    hashes={r['sha256'].lower():r['id'] for r in rows}
    if len(hashes)!=len(rows):
        raise ValueError('Duplicate staged bytes')
    match=[];groups=defaultdict(list)
    for row in rows:
        validate_catmus_development(row)
        if row['training_approved']!='false' or row['original_partition']!='train' or row['partition'] not in ('train','validation'):
            raise ValueError('Unexpected staged row')
        image=(staged/row['image_path']).resolve(strict=True)
        if not image.is_relative_to(staged):
            raise ValueError('Invalid image path')
        verify(image,row['sha256'])
        groups[row['group']].append(row)
    specs=[(str(Path(p).resolve(strict=True)),h.lower()) for p,h in args.protected]
    ids={r['id'] for r in rows};group_ids=set(groups)
    for path,h in specs:
        verify(path,h)
        for row in stream(path):
            if row.get('sha256','').lower() in hashes or row.get('id') in ids or row.get('group') in group_ids:
                match.append({'source':path,'id':row.get('id'),'sha256':row.get('sha256')})
    jsonl_specs=[(str(Path(p).resolve(strict=True)),h.lower()) for p,h in args.protected_jsonl]
    for path,h in jsonl_specs:
        verify(path,h)
        with Path(path).open(encoding='utf8') as f:
            for n,line in enumerate(f,1):
                if line.strip():
                    for value in json_strings(json.loads(line)):
                        if value.lower() in hashes or value in ids or value in group_ids:
                            match.append({'source':path,'line':n,'identity':value})
    inventory=args.inventory.resolve(strict=True)
    verify(inventory,args.inventory_sha256)
    for n,row in enumerate(stream(inventory),1):
        if row.get('sha256','').lower() in hashes:
            match.append({'source':str(inventory),'path':row.get('path'),'member':row.get('member'),'status':row.get('status'),'sha256':row['sha256']})
        if n%1000000==0:
            print(f'Overlap audit: {n:,} inventory rows',flush=True)
    output.mkdir(parents=True,exist_ok=False)
    template=[]
    for group, members in sorted(groups.items()):
        first=members[0]
        source=first['source_reference']
        policy=next((url for key,url in POLICIES.items() if key in source.lower()),'')
        template.append({'group':group,'shelfmark':first.get('original_group',''),'partition':first['partition'],
                         'lines':len(members),'date_min':first.get('date_min',''),'date_max':first.get('date_max',''),
                         'source_reference':source,'source_project':first.get('source',''),'publisher_licence':CARD,'institution_policy':policy,
                         'publisher_century':first.get('publisher_century',''),'date_review':first.get('date_review',''),'date_review_reference':first.get('date_review_reference',''),
                         'item_rights_evidence':'','rights_decision':'PENDING','parent_and_near_overlap_review':'PENDING','reviewer':''})
    with (output/'rights-review.csv').open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(template[0]));w.writeheader();w.writerows(template)
    json_write(output/'audit.json',{'staged':str(staged),'manifest_sha256':sha(manifest),'protected':specs,'protected_jsonl':jsonl_specs,
        'inventory':str(inventory),'inventory_sha256':args.inventory_sha256,'exact_overlaps':match,
        'publisher_gen_split':dict(Counter(r['publisher_gen_split'] for r in rows)), 'pending_date_groups':sorted({r['group'] for r in rows if r.get('date_review')=='CONFLICT_PENDING'}),
        'groups':len(groups),'lines':len(rows),'partitions':dict(Counter(r['partition'] for r in rows)),
        'scope':'local noncommercial post-submission research only; no redistribution or production approval',
        'rights_and_near_overlap':'PENDING_HUMAN_REVIEW','reserved_test_evaluated':False})
    print(json.dumps({'lines':len(rows),'groups':len(groups),'exact_overlap_matches':len(match),'review':str(output/'rights-review.csv')},indent=2))


def release(args):
    review=args.review.resolve()
    audit_record=json.loads((review/'audit.json').read_text())
    if audit_record['exact_overlaps']:
        raise ValueError('Overlap found: adjudicate it before approving.')
    staged=Path(audit_record['staged'])
    manifest=staged/'manifest-staged.csv'
    verify(manifest,audit_record['manifest_sha256'])
    rows=read_rows(manifest)
    for row in rows:
        validate_catmus_development(row)
    groups={r['group'] for r in rows}
    decisions=read_rows(review/'rights-review.csv')
    if len(decisions)!=len(groups) or {r['group'] for r in decisions}!=groups:
        raise ValueError('One independent review row per manuscript is required')
    for row in decisions:
        if row['rights_decision']!='APPROVED_LOCAL_RESEARCH' or row['parent_and_near_overlap_review']!='REVIEWED_NO_KNOWN_OVERLAP' or not row['item_rights_evidence'].strip() or row['reviewer'].strip()!=args.reviewer:
            raise ValueError(f'Pending rights or protected parent/near-overlap review: {row["group"]}')
    reference=f'Local noncommercial research only; audit={review/"audit.json"} SHA256={sha(review/"audit.json")}; rights={review/"rights-review.csv"} SHA256={sha(review/"rights-review.csv")}'
    approve(staged,audit_record['manifest_sha256'],audit_record['protected'],args.reviewer,reference,args.output)


def main():
    p=argparse.ArgumentParser(description='Local CATMuS review and explicit manuscript-level approval')
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('audit')
    q.add_argument('--staged',type=Path,required=True)
    q.add_argument('--inventory',type=Path,required=True)
    q.add_argument('--inventory-sha256',required=True)
    q.add_argument('--protected',nargs=2,action='append',required=True)
    q.add_argument('--protected-jsonl',nargs=2,action='append',default=[])
    q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('approve')
    q.add_argument('--review',type=Path,required=True)
    q.add_argument('--reviewer',required=True)
    q.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.command=='audit':
        audit(args)
    else:
        release(args)


if __name__=='__main__':
    main()
