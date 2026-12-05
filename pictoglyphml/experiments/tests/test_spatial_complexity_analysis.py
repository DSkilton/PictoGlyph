import csv
import json
import tempfile
import unittest
from pathlib import Path

from pictoglyphml.experiments import spatial_complexity_analysis as s


def encode(obj):
    return json.dumps(obj, sort_keys=True).encode()


def jsonl(rows):
    return b'\n'.join(encode(r) for r in rows) + b'\n'


def record(i, box, line=0, page=0, image='a'*64):
    return {'annotation_id': f'annotation-{page}-{line}-{i}', 'dataset': 'MEH', 'image': {'sha256': image, 'width': 100, 'height': 100, 'path': '/nonexistent/image.png', 'orientation': 1}, 'box': box, 'line_box': [0, 0, 100, 50], 'coordinate_convention': s.CONVENTION, 'source': {'sha256': 'b'*64, 'record_index': page, 'line_index': line, 'sign_index': i, 'manifest_sha256': ''}, 'databaseImportApproved': False, 'trainingDataApproved': False}


def review(r, decision, blocked=False):
    return {**r, 'review': {'decision': decision}, 'reverification_status': 'BLOCKED' if blocked else 'VERIFIED_BYTES'}


class GeometryTests(unittest.TestCase):
    def test_disjoint_and_touching(self):
        self.assertEqual(s.pair_metrics([0,0,10,10], [13,14,20,20]), (0,0,5))
        self.assertEqual(s.pair_metrics([0,0,10,10], [10,0,20,10]), (0,0,0))

    def test_containment(self):
        iou, smaller, gap = s.pair_metrics([0,0,10,10], [2,2,4,4])
        self.assertAlmostEqual(iou, .04)
        self.assertEqual((smaller, gap), (1,0))

    def test_difficulty(self):
        self.assertEqual(s.difficulty(.15, 0, 0, .15, .15), 'COMPLEX')
        self.assertEqual(s.difficulty(.01, 0, 0, .15, .15), 'MODERATE')
        self.assertEqual(s.difficulty(0, .15, 0, .15, .15), 'MODERATE')
        self.assertEqual(s.difficulty(0, .16, 0, .15, .15), 'EASY')
        self.assertEqual(s.difficulty(0, None, .01, .15, .15), 'COMPLEX')

    def test_invalid_thresholds(self):
        for value in (0, -1, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                s.analyse({}, {}, {}, set(), overlap_threshold=value)

    def test_line_grouping_and_missing(self):
        a, b, c = record(0,[0,0,10,10]), record(1,[8,0,18,10]), record(0,[0,0,10,10],line=1)
        rows = {r['annotation_id']: r for r in (a,b,c)}
        keys = {s.source_key(a)[:3]: 3, s.source_key(c)[:3]: 1, ('b'*64,0,2): 0}
        signs, lines = s.analyse(rows, {}, keys, set(keys))
        self.assertEqual(len(signs),3)
        self.assertEqual(lines[0]['curriculum_status'],'HOLD_INCOMPLETE_SOURCE_LINE')
        self.assertEqual(lines[0]['overlapping_pairs'],1)
        self.assertAlmostEqual(signs[0]['max_intersection_over_smaller'],.2)
        self.assertIsNone(signs[2]['nearest_gap_px'])
        self.assertEqual(lines[1]['difficulty'],'EASY')
        self.assertEqual(lines[2]['curriculum_status'],'HOLD_NO_ELIGIBLE_SIGNS')

    def test_review_hold_and_denominators(self):
        a,b,c = record(0,[0,0,10,10]), record(1,[20,0,30,10]), record(2,[40,0,50,10])
        rows = {r['annotation_id']: r for r in (a,b,c)}
        reviewed = {a['annotation_id']:review(a,'ACCEPT'), b['annotation_id']:review(b,'UNCERTAIN'), c['annotation_id']:review(c,'REJECT',True)}
        keys = {s.source_key(a)[:3]:3}
        signs, lines = s.analyse(rows, reviewed, keys, set(keys))
        self.assertEqual(lines[0]['curriculum_status'],'HOLD_BLOCKED_REVIEW')
        summary=s.summarize(signs,lines)
        easy=summary['review_by_difficulty'][0]
        self.assertEqual(easy['reviewed'],2)
        self.assertEqual(easy['accepted_fraction_all'],.5)
        self.assertEqual(easy['accepted_fraction_definite'],1)
        self.assertEqual(summary['blocked_reviews_excluded'],1)
        reviewed.pop(c['annotation_id'])
        self.assertEqual(s.analyse(rows,reviewed,keys,set(keys))[1][0]['curriculum_status'],'HOLD_GEOMETRY_REVIEW')

    def test_outside_parent(self):
        a=record(0,[10,40,20,60])
        keys={s.source_key(a)[:3]:1}
        signs,lines=s.analyse({a['annotation_id']:a},{},keys,set(keys))
        self.assertEqual(signs[0]['outside_parent_fraction'],.5)
        self.assertEqual(lines[0]['curriculum_status'],'HOLD_PARENT_BOUNDARY_REVIEW')


class FrozenInputTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root=Path(temp.name)
        self.pilot=root/'pilot'; self.pilot.mkdir()
        self.output=root/'analysis'
        self.manifest=root/'meh.csv'
        self.labels=self.pilot/'e05-review-labels.json'
        self.a=record(0,[0,0,10,10]); self.b=record(1,[20,0,30,10])
        rows=[]
        common={'dataset':'MEH','annotation_sha256':'b'*64,'record_index':0,'image_sha256':'a'*64,'status':'SOURCE_PROVIDED_UNVERIFIED','error':''}
        rows.extend([{**common,'level':'page'},{**common,'level':'line','line_index':0}])
        for i,r in enumerate((self.a,self.b)):
            rows.append({**common,'level':'sign','line_index':0,'sign_index':i,**dict(zip(('x1','y1','x2','y2'),r['box']))})
        with self.manifest.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,sorted({k for r in rows for k in r}));writer.writeheader();writer.writerows(rows)
        manifest_sha=s.sha(self.manifest.read_bytes())
        for r in (self.a,self.b): r['source']['manifest_sha256']=manifest_sha
        stage=jsonl([self.a,self.b]); stage_sha=s.sha(stage)
        packet=encode({'version':'1.1.0','stage_sha256':stage_sha,'manifest_sha256':manifest_sha,'items':[{'annotation_id':r['annotation_id'],'box':r['box'],'line_box':r['line_box'],'width':100,'height':100} for r in (self.a,self.b)]})
        packet_sha=s.sha(packet)
        summary={'version':'1.1.0','coordinate_convention':s.CONVENTION,'stage_sha256':stage_sha,'packet_sha256':packet_sha,'manifest_sha256':manifest_sha,'manifest_path':str(self.manifest),'source_level_counts':{'page':1,'line':1,'sign':2},'eligible_signs':2,'sampled_signs':2,'code_sha256':'c'*64}
        for name,data in [('summary.json',encode(summary)),('staged_annotations.jsonl',stage),('review_packet.json',packet)]: (self.pilot/name).write_bytes(data)
        decisions={self.a['annotation_id']:{'decision':'ACCEPT','note':'','reviewed_at':'2026-12-04T13:00:00Z'}}
        labels=encode({'version':'1.1.0','packet_sha256':packet_sha,'decisions':decisions,'reviewer':'test'})
        self.labels.write_bytes(labels); labels_sha=s.sha(labels)
        self.evaluation=self.pilot/('evaluation-'+labels_sha[:16]); self.evaluation.mkdir()
        reviewed={**self.a,'review':{**decisions[self.a['annotation_id']],'labels_sha256':labels_sha,'packet_sha256':packet_sha},'reverification_status':'VERIFIED_BYTES'}
        (self.evaluation/'reviewed_annotations.jsonl').write_bytes(jsonl([reviewed]))
        (self.evaluation/'summary.json').write_bytes(encode({'version':'1.1.0','labels_sha256':labels_sha,'packet_sha256':packet_sha,'reviewed':1,'unreviewed_sample':1,'decisions':{'ACCEPT':1},'blocked_review_records':0}))

    def test_roundtrip_without_images(self):
        report=s.run(self.pilot,self.labels,self.output)
        self.assertEqual(report['staged_signs'],2)
        self.assertEqual(report['proposed_lines_by_difficulty'],{'EASY':1})
        self.assertFalse(report['trainingDataApproved'])
        self.assertFalse(report['databaseImportApproved'])
        self.assertEqual(len(report['output_hashes']),4)
        for name,digest in report['output_hashes'].items(): self.assertEqual(s.sha((self.output/name).read_bytes()),digest)
        with self.assertRaises(FileExistsError): s.run(self.pilot,self.labels,self.output)

    def test_tampered_stage(self):
        path=self.pilot/'staged_annotations.jsonl'
        path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'Stage checksum'): s.run(self.pilot,self.labels,self.output)
        self.assertFalse(self.output.exists())

    def test_tampered_manifest(self):
        self.manifest.write_bytes(self.manifest.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'Manifest checksum'): s.run(self.pilot,self.labels,self.output)

    def test_wrong_packet(self):
        data=json.loads(self.labels.read_bytes());data['packet_sha256']='0'*64;self.labels.write_bytes(encode(data))
        with self.assertRaisesRegex(ValueError,'Labels packet mismatch'): s.run(self.pilot,self.labels,self.output)

    def test_changed_review_geometry(self):
        path=self.evaluation/'reviewed_annotations.jsonl';data=json.loads(path.read_bytes());data['box']=[1,1,9,9];path.write_bytes(jsonl([data]))
        with self.assertRaisesRegex(ValueError,'Reviewed geometry/source mismatch'): s.run(self.pilot,self.labels,self.output)

    def test_output_inside_pilot(self):
        with self.assertRaisesRegex(ValueError,'outside the frozen'): s.run(self.pilot,self.labels,self.pilot/'new')


if __name__ == '__main__':
    unittest.main()
