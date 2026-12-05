import csv
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from pictoglyphml.experiments import annotation_coordinate_validation as e


class E05Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.root = base / 'data'
        self.root.mkdir()
        self.out = base / 'out'
        self.image = self.root / 'scripts/egyptian-meh/extracted/images/test.png'
        self.image.parent.mkdir(parents=True)
        Image.new('RGB', (100, 80), 'white').save(self.image)
        self.sign = {'x1': 10, 'y1': 12, 'x2': 25, 'y2': 30, 'text': 'A1', 'label': 'Hieroglyph'}
        self.line = {'bbox': {'x1': 0, 'y1': 0, 'x2': 90, 'y2': 40}, 'direction': 'ltr', 'hieroglyphs': [self.sign]}
        self.page = {'image_name': 'test.png', 'original_width': 100, 'original_height': 80, 'lines': [self.line]}
        self.source = self.image.parent.parent / 'annotations.json'
        self.source.write_bytes(e.encode([self.page]))
        self.manifest = self.root / 'meh_manifest.csv'
        common = dict(dataset='MEH', annotation_file=str(self.source), annotation_sha256=e.digest(self.source.read_bytes()), record_index=0, image_path=str(self.image), image_sha256=e.digest(self.image.read_bytes()), width=100, height=80, orientation=1, declared_width=100, declared_height=80, split_group='MEH:page:test.png', status='SOURCE_PROVIDED_UNVERIFIED')
        self.rows = [dict(common, level='page', raw_annotation=json.dumps(self.page)), dict(common, level='line', line_index=0, direction='ltr', raw_annotation=json.dumps(self.line), **self.line['bbox']), dict(common, level='sign', line_index=0, sign_index=0, source_label='Hieroglyph', gardiner='A1', direction='ltr', raw_annotation=json.dumps(self.sign), **{k:self.sign[k] for k in ('x1','y1','x2','y2')})]
        self.write_manifest()

    def write_manifest(self):
        with self.manifest.open('w', newline='', encoding='utf-8') as stream:
            w=csv.DictWriter(stream, sorted(e.FIELDS))
            w.writeheader(); w.writerows(self.rows)

    def prepare(self):
        return e.prepare(self.manifest, self.root, self.out, 120, 17)

    def labels(self, choice='ACCEPT'):
        raw=(self.out/'review_packet.json').read_bytes()
        packet=json.loads(raw)
        labels=self.out/'labels.json'
        labels.write_bytes(e.encode({'version':e.VERSION,'packet_sha256':e.digest(raw),'reviewer':'test-reviewer','decisions':{packet['items'][0]['annotation_id']:{'decision':choice,'note':'test observation','reviewed_at':'2026-12-04T12:00:00Z'}}}))
        return labels

    def test_roundtrip(self):
        result=self.prepare()
        self.assertEqual(result['eligible_signs'],1)
        self.assertEqual(result['sampled_signs'],1)
        self.assertNotIn('A1', (self.out/'review_packet.json').read_text())
        report=e.evaluate(self.out,self.labels(),self.root)
        self.assertEqual(report['decisions'],{'ACCEPT':1})
        dest=next(self.out.glob('evaluation-*'))
        row=json.loads((dest/'accepted_geometry.jsonl').read_text())
        self.assertEqual(row['source']['gardiner'],'A1')
        self.assertEqual(row['source_label_status'],'SOURCE_PROVIDED_UNVERIFIED')
        self.assertFalse(row['trainingDataApproved'])
        self.assertFalse(row['databaseImportApproved'])
        self.assertEqual(row['review']['note'],'test observation')
        self.assertEqual(row['review']['reviewed_at'],'2026-12-04T12:00:00Z')
        self.assertEqual(row['box'],[10,12,25,30])
        self.assertEqual(e.digest(self.image.read_bytes()),self.rows[0]['image_sha256'])
        self.assertEqual(len(list(self.root.rglob('*.png'))),1)

    def test_reject_is_retained(self):
        self.prepare(); e.evaluate(self.out,self.labels('REJECT'),self.root)
        dest=next(self.out.glob('evaluation-*'))
        self.assertEqual((dest/'accepted_geometry.jsonl').read_bytes(),b'')
        self.assertIn('REVIEWER_REJECTED',(dest/'reviewed_annotations.jsonl').read_text())

    def test_geometry(self):
        for bad in ([0,0,101,80], [2,2,2,5], [-1,0,5,5], [0,0,5.5,8]):
            with self.assertRaises(ValueError): e.geometry(bad,100,80)
        self.assertEqual(e.geometry([0,0,100,80],100,80),[0,0,100,80])

    def test_changed_image(self):
        self.prepare(); labels=self.labels()
        Image.new('RGB',(100,80),'black').save(self.image)
        report=e.evaluate(self.out,labels,self.root)
        self.assertEqual(report['blocked_accepted_records'],1)
        self.assertEqual(report['accepted_staging_records'],0)
        self.assertIn('IMAGE_SHA_MISMATCH',next(self.out.glob('evaluation-*/blocked.jsonl')).read_text())

    def test_changed_manifest(self):
        self.prepare(); labels=self.labels()
        self.rows[2]['gardiner']='B1'; self.write_manifest()
        with self.assertRaisesRegex(ValueError,'MANIFEST_CHANGED'): e.evaluate(self.out,labels,self.root)

    def test_bad_source_label(self):
        self.rows[2]['gardiner']='B1'; self.write_manifest()
        _, records, issues, _=e.stage(self.manifest,self.root)
        self.assertEqual(records,[]); self.assertIn('SOURCE_LABEL',issues[0]['reason'])

    def test_flagged_sign(self):
        self.rows[2]['status']='REVIEW_REQUIRED';self.rows[2]['error']='MISSING_GARDINER_LABEL';self.write_manifest()
        _,records,issues,_=e.stage(self.manifest,self.root)
        self.assertEqual(records,[]);self.assertIn('SOURCE_REVIEW_REQUIRED',issues[0]['reason'])

    def test_wrong_packet_and_no_overwrite(self):
        self.prepare(); labels=self.labels(); data=json.loads(labels.read_text());data['packet_sha256']='0'*64;labels.write_bytes(e.encode(data))
        with self.assertRaisesRegex(ValueError,'REVIEW_EXPORT_IDENTITY_MISMATCH'): e.evaluate(self.out,labels,self.root)
        with self.assertRaises(FileExistsError): self.prepare()

    def test_tampered_staging(self):
        self.prepare(); labels=self.labels(); p=self.out/'staged_annotations.jsonl';p.write_bytes(p.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'STAGING_OR_PACKET_HASH_MISMATCH'):e.evaluate(self.out,labels,self.root)

    def test_flagged_parent_preserved(self):
        self.rows[1]['status']='REVIEW_REQUIRED'; self.rows[1]['error']='TEST_PARENT'; self.write_manifest()
        _, records, issues, _=e.stage(self.manifest,self.root)
        self.assertEqual(records,[])
        self.assertTrue(any(i['level']=='line' and i['original_error']=='TEST_PARENT' for i in issues))

    def test_duplicate_source_page(self):
        self.source.write_bytes(e.encode([self.page,self.page]))
        for row in self.rows: row['annotation_sha256']=e.digest(self.source.read_bytes())
        self.write_manifest()
        _, records, issues, _=e.stage(self.manifest,self.root)
        self.assertEqual(records,[])
        self.assertIn('DUPLICATE_SOURCE_PAGE_NAME',issues[0]['reason'])

    def test_timezone_required(self):
        self.prepare(); labels=self.labels(); data=json.loads(labels.read_text())
        next(iter(data['decisions'].values()))['reviewed_at']='2026-12-04T12:00:00'
        labels.write_bytes(e.encode(data))
        with self.assertRaisesRegex(ValueError,'REVIEW_TIMESTAMP_REQUIRES_TIMEZONE'): e.evaluate(self.out,labels,self.root)

    def test_source_path_restriction(self):
        other=self.root/'annotations.json'; other.write_bytes(self.source.read_bytes())
        for row in self.rows: row['annotation_file']=str(other)
        self.write_manifest()
        _,records,issues,_=e.stage(self.manifest,self.root)
        self.assertEqual(records,[])
        self.assertIn('Outside dataset root',issues[0]['reason'])


if __name__=='__main__': unittest.main()
