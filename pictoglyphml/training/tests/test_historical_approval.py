import csv
import gzip
import json
from collections import Counter

import pytest
from PIL import Image
from pictoglyphml.datasets import historical_approval as h


def write_csv(path, rows):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path,'wt',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


@pytest.fixture
def fixture(tmp_path,monkeypatch):
    release=tmp_path/'draft'; release.mkdir(); rows=[]
    for i,(part,group) in enumerate([('train','10'),('train','11'),('validation','12'),('test','13')]):
        for j,variant in enumerate(('U+304B','U+1B019')):
            path=release/'temp.jpg'; Image.new('RGB',(12,12),(i*45,j*100,7)).save(path)
            sha=h.digest(path); target=release/f'images/{sha[:2]}/{sha}.jpg'; target.parent.mkdir(parents=True,exist_ok=True); path.rename(target)
            rows.append(dict(id=f'{h.COLLECTION}:{sha}',image_path=str(target.relative_to(release)),sha256=sha,label=f'{h.COLLECTION}:{variant}',group=f'{h.COLLECTION}:{group}',partition=part,material='unknown',representation='unknown',training_approved='false',sound_unicode='U+304B',variant_unicode=variant,source_member=f'U+304B/{variant}/U+304B_{group}_1_1_X0_Y0.jpg',source_archive=h.ARCHIVE,source_url=h.URL,licence='CC BY-SA 4.0'))
    draft=release/'manifest-draft.csv'; write_csv(draft,rows)
    modern=tmp_path/'modern.csv'; reserved=tmp_path/'reserved.csv.gz'
    write_csv(modern,[{'sha256':'a'*64}]); write_csv(reserved,[{'sha256':'b'*64}])
    for name,value in {'DRAFT_SHA':h.digest(draft),'MODERN_SHA':h.digest(modern),'RESERVED_SHA':h.digest(reserved),'COUNTS':dict(Counter(r['partition'] for r in rows)),'CLASSES':dict.fromkeys(('train','validation','test'),2),'GROUPS':{'train':2,'validation':1,'test':1}}.items(): monkeypatch.setattr(h,name,value)
    summary={'status':'DRAFT_REVIEW_REQUIRED','training_approved':False,'manifest_sha256':h.DRAFT_SHA,'archive_sha256':h.ARCHIVE_SHA,'candidate_audit_sha256':h.AUDIT_SHA,'reserved_audit_sha256':h.RESERVED_SHA,'publisher_md5':'fa49df49868436c6bbb2bf3996e62d8c','counts':h.COUNTS,'classes':h.CLASSES,'licence':'CC BY-SA 4.0','attribution':['test attribution'],'limitations':['synthetic']}
    (release/'summary.json').write_text(json.dumps(summary))
    return release,modern,reserved,rows


def test_review_and_approval(tmp_path,fixture):
    release,modern,reserved,rows=fixture; review=tmp_path/'review'; approved=tmp_path/'approved'
    h.review(release,modern,reserved,review)
    selected=list(h.rows_from(review/'samples.csv'))
    assert len(selected)==4 and all(r['partition']=='train' for r in selected)
    h.approve(release,modern,reserved,review,approved,'DS')
    assert all(r['training_approved']=='true' for r in h.rows_from(approved/'manifest.csv'))
    assert all(r['training_approved']=='false' for r in h.rows_from(release/'manifest-draft.csv'))
    evidence=json.loads((approved/'approval.json').read_text()); assert evidence['job_id']=='ancient-cnn' and evidence['manifest_sha256']==h.digest(approved/'manifest.csv')


def test_reject_reserved_overlap(fixture,monkeypatch):
    release,modern,reserved,rows=fixture; write_csv(reserved,[{'sha256':rows[0]['sha256']}]); monkeypatch.setattr(h,'RESERVED_SHA',h.digest(reserved))
    summary=json.loads((release/'summary.json').read_text()); summary['reserved_audit_sha256']=h.RESERVED_SHA; (release/'summary.json').write_text(json.dumps(summary))
    with pytest.raises(ValueError,match='excluded'): h.inspect(release,modern,reserved)


def test_reject_changed_review(tmp_path,fixture):
    release,modern,reserved,_=fixture; review=tmp_path/'review'; h.review(release,modern,reserved,review)
    (review/'review.html').write_text('changed')
    with pytest.raises(ValueError,match='Checksum mismatch'): h.approve(release,modern,reserved,review,tmp_path/'approved','DS')
