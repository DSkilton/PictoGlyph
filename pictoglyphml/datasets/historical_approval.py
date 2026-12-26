from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import html
import io
import json
import random
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from PIL import Image

DRAFT_SHA = 'c9d3ff030c4c28cebb76f072fc41f42ef250332d0fc70f89f929fa3c180517c2'
MODERN_SHA = '2d51efc1b185310e15e490f287ca15c78d462ffca9d67d81d4bbf681e92347eb'
RESERVED_SHA = '9bbc90c992a6770231b9646c86e5e9939cc13225363240e1a2af91c3f945f43f'
ARCHIVE_SHA = '6b719f6961c5ae1dee4911989ddc76eab1665f1f71afcc61b6c553952db7f205'
AUDIT_SHA = '6cba2ec12fa063a2e28ebd1dd27cc19262b388119e02ce3bf0f1fe18fd80c8f3'
COUNTS = {'train': 261164, 'validation': 33064, 'test': 32717}
CLASSES = {'train': 93, 'validation': 84, 'test': 75}
GROUPS = {'train': 33, 'validation': 5, 'test': 3}
COLLECTION = 'classical-hiragana'
ARCHIVE = 'overnight-images-batch2/classical-hiragana/Jibo-labeled Hentaigana Image Dataset.zip'
URL = 'https://doi.org/10.5281/zenodo.18765466'
NAME = re.compile(r'(U\+[0-9A-F]{4,6})_(\d+)_(\d+)_(\d+)_X(\d+)_Y(\d+)')
SHA = re.compile(r'[0-9a-f]{64}')
CHECKS = ('rights', 'canonical_labels', 'provenance_groups', 'cross_source_duplicates', 'reserved_holdouts', 'cohort_scope')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pinned(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Checksum mismatch: {path}')


def rows_from(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def inspect(release, modern, reserved):
    draft = release / 'manifest-draft.csv'
    pinned(draft, DRAFT_SHA)
    pinned(modern, MODERN_SHA)
    pinned(reserved, RESERVED_SHA)
    summary = json.loads((release / 'summary.json').read_text())
    expected = {'status':'DRAFT_REVIEW_REQUIRED','training_approved':False,'manifest_sha256':DRAFT_SHA,'archive_sha256':ARCHIVE_SHA,'candidate_audit_sha256':AUDIT_SHA,'reserved_audit_sha256':RESERVED_SHA,'publisher_md5':'fa49df49868436c6bbb2bf3996e62d8c','counts':COUNTS,'classes':CLASSES,'licence':'CC BY-SA 4.0'}
    if any(summary.get(k) != v for k,v in expected.items()) or not summary.get('attribution'):
        raise ValueError('Draft summary differs from recorded preparation')
    forbidden = {r['sha256'] for r in rows_from(modern)}
    forbidden.update(r['sha256'] for r in rows_from(reserved))
    rows = list(rows_from(draft))
    hashes, members, groups = set(), set(), {}
    classes, group_counts = defaultdict(set), defaultdict(set)
    counts = Counter()
    for r in rows:
        sha, part, member = r['sha256'], r['partition'], PurePosixPath(r['source_member'])
        match = NAME.fullmatch(member.stem)
        if not match or len(member.parts)<3 or not SHA.fullmatch(sha) or sha in hashes or sha in forbidden or str(member) in members:
            raise ValueError(f'Invalid, duplicate or excluded row: {r["id"]}')
        sound, manuscript, *_ = match.groups()
        variant = member.parent.name.split(' ',1)[0]
        if (part not in COUNTS or r['training_approved'] != 'false' or r['label'] != f'{COLLECTION}:{variant}' or r['variant_unicode'] != variant or r['sound_unicode'] != sound or sound != member.parent.parent.name or r['group'] != f'{COLLECTION}:{manuscript}' or groups.setdefault(r['group'],part) != part or r['id'] != f'{COLLECTION}:{sha}' or r['image_path'] != f'images/{sha[:2]}/{sha}.jpg' or r['source_archive'] != ARCHIVE or r['source_url'] != URL or r['licence'] != 'CC BY-SA 4.0' or member.suffix.lower() != '.jpg'):
            raise ValueError(f'Identity, group or source mismatch: {r["id"]}')
        if not re.fullmatch(r'U\+[0-9A-F]{4,6}', variant):
            raise ValueError('Invalid variant codepoint')
        chr(int(variant[2:],16))
        hashes.add(sha); members.add(str(member)); counts[part]+=1
        classes[part].add(r['label']); group_counts[part].add(r['group'])
    if dict(counts)!=COUNTS or {p:len(v) for p,v in classes.items()}!=CLASSES or {p:len(v) for p,v in group_counts.items()}!=GROUPS or any(classes[p]-classes['train'] for p in ('validation','test')):
        raise ValueError('Partition support or counts changed')
    return rows, summary


def sample(rows, per_class=8):
    by_label = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r['partition']=='train':
            by_label[r['label']][r['group']].append(r)
    rng = random.Random(17)
    result = []
    for label, groups in sorted(by_label.items()):
        names = sorted(groups)
        rng.shuffle(names)
        for g in names:
            rng.shuffle(groups[g])
        selected = []
        while len(selected)<per_class and any(groups.values()):
            for g in names:
                if groups[g] and len(selected)<per_class:
                    selected.append(groups[g].pop())
        result.extend(selected)
    return result


def review(release, modern, reserved, output):
    rows, summary = inspect(release, modern, reserved)
    selected = sample(rows)
    counts = Counter(r['label'] for r in rows if r['partition']=='train')
    output.mkdir(parents=True, exist_ok=False)
    with (output/'samples.csv').open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(selected[0])); writer.writeheader(); writer.writerows(selected)
    esc=html.escape
    with (output/'review.html').open('x',encoding='utf-8') as stream:
        stream.write('<!doctype html><meta charset="utf-8"><title>Hiragana publisher label review</title><style>body{font:16px system-ui;max-width:1150px;margin:auto;padding:24px}section{border-top:1px solid #aaa;padding:15px 0}.samples{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0;width:120px}img{width:100px;height:100px;object-fit:contain;background:#eee}figcaption{font-size:11px;overflow-wrap:anywhere}h2{margin:8px 0}</style><h1>Historical Hiragana — publisher label review</h1><p>Training images only. Compare publisher variant and sound labels against samples; rare classes may have fewer samples. This is not expert verification of all images. If a class appears incorrect, do not approve.</p>')
        grouped=defaultdict(list)
        for r in selected: grouped[r['label']].append(r)
        for label, examples in grouped.items():
            variant=examples[0]['variant_unicode']; glyph=chr(int(variant[2:],16)); sounds=sorted({r['sound_unicode'] for r in examples})
            stream.write(f'<section><h2>{esc(variant)} — {esc(glyph)} — {counts[label]:,} training images</h2><p>{esc(unicodedata.name(glyph,"Unicode character"))}; sample sound codes: {esc(", ".join(sounds))}</p><div class="samples">')
            for r in examples:
                path=release/r['image_path']; pinned(path,r['sha256'])
                with Image.open(path) as image:
                    image.thumbnail((100,100)); buffer=io.BytesIO(); image.convert('RGB').save(buffer,format='PNG')
                data=base64.b64encode(buffer.getvalue()).decode()
                stream.write(f'<figure><img alt="Publisher sample" src="data:image/png;base64,{data}"><figcaption>{esc(r["group"])}<br>{esc(r["sound_unicode"])}</figcaption></figure>')
            stream.write('</div></section>')
    record={'draft_sha256':DRAFT_SHA,'samples_sha256':digest(output/'samples.csv'),'html_sha256':digest(output/'review.html'),'classes':len(counts),'sample_count':len(selected),'test_images_read':0}
    (output/'review.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2)); print(output/'review.html')


def approve(release, modern, reserved, review_dir, output, reviewer):
    rows, summary=inspect(release,modern,reserved)
    record=json.loads((review_dir/'review.json').read_text())
    if not reviewer.strip() or record.get('draft_sha256')!=DRAFT_SHA or record.get('classes')!=CLASSES['train'] or record.get('test_images_read')!=0:
        raise ValueError('Missing or wrong review evidence')
    pinned(review_dir/'samples.csv',record['samples_sha256']); pinned(review_dir/'review.html',record['html_sha256'])
    reviewed=list(rows_from(review_dir/'samples.csv'))
    if reviewed!=sample(rows) or len(reviewed)!=record['sample_count']:
        raise ValueError('Review sample changed')
    for r in reviewed: pinned(release/r['image_path'],r['sha256'])
    if output.exists(): raise ValueError('Approval output already exists')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage=Path(temp)/'release'; stage.mkdir(); manifest=stage/'manifest.csv'
        with manifest.open('x',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(dict(r,training_approved='true') for r in rows)
        evidence={'status':'APPROVED_LOCAL_PUBLISHER_LABEL_BENCHMARK','job_id':'ancient-cnn','reviewer':reviewer,'approved_at':datetime.now(timezone.utc).isoformat(),'training_approved':True,'manifest_sha256':digest(manifest),'image_root':str(release),'counts':COUNTS,'scope':'Local MSc research, publisher variant-label classification on historical Hiragana only; no image redistribution.','checks':dict.fromkeys(CHECKS,True),'evidence':'Operator explicitly accepted publisher labels and sampled training review for the scoped benchmark. Eligibility checks are scoped, not universal or expert certification.','check_scope':{'rights':'Publisher CC BY-SA 4.0; retain both attributions.','canonical_labels':'Publisher Unicode variants and filename/folder agreement; not expert-verified canonical database identities.','provenance_groups':'Numeric manuscript identifiers, disjoint partitions; not writer-disjoint.','cross_source_duplicates':'Unique exact hashes within release and no exact hash overlap with pinned modern manifest; near duplicates not certified.','reserved_holdouts':'No exact hash overlap with pinned reserved inventory; historical test not used in label review.','cohort_scope':'Hiragana only, not all ancient scripts.'},'attribution':summary['attribution'],'licence':summary['licence'],'input_sha256':{str(p):digest(p) for p in (release/'manifest-draft.csv',release/'summary.json',modern,reserved,review_dir/'review.json',review_dir/'samples.csv',review_dir/'review.html')},'limitations':summary['limitations']}
        (stage/'approval.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False)+'\n')
        if output.exists(): raise ValueError('Approval output already exists')
        stage.rename(output)
    print(json.dumps({'manifest':str(output/'manifest.csv'),'sha256':evidence['manifest_sha256'],'audit':str(output/'approval.json'),'queue_approval_pending':True},indent=2))


def main():
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest='command',required=True)
    for command in ('review','approve'):
        p=sub.add_parser(command)
        for name in ('release','modern','reserved','output'): p.add_argument('--'+name,type=Path,required=True)
        if command=='approve':
            p.add_argument('--review-dir',type=Path,required=True); p.add_argument('--reviewer',required=True); p.add_argument('--confirm-publisher-label-review',action='store_true',required=True); p.add_argument('--confirm-local-training',action='store_true',required=True)
    a=parser.parse_args()
    if a.command=='review': review(a.release,a.modern,a.reserved,a.output)
    else: approve(a.release,a.modern,a.reserved,a.review_dir,a.output,a.reviewer)


if __name__=='__main__': main()
