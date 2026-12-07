import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from pictoglyphml.experiments import curriculum_difficulty_analysis as analysis
from pictoglyphml.experiments import experiment_reporting as reporting


class CurriculumTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'input'
        self.source.mkdir()
        self.output = self.root / 'output'
        self.signs = [self.sign('a', 'a1', 0, 'EASY', 2), self.sign('a', 'a2', 1, 'COMPLEX', 2), self.sign('b', 'b1', 0, 'EASY', 1, 'REJECT'), self.sign('c', 'c1', 0, 'EASY', 1, excluded=1)]
        self.lines = [self.line('a', 2, 'COMPLEX', analysis.PROPOSED), self.line('b', 1, 'EASY', 'HOLD_GEOMETRY_REVIEW', rejected=1), self.line('c', 1, 'EASY', 'HOLD_INCOMPLETE_SOURCE_LINE', excluded=1), self.line('d', 0, 'NOT_ASSESSED', 'HOLD_NO_ELIGIBLE_SIGNS', excluded=1)]
        self.write_fixture()

    def sign(self, line, identity, index, difficulty, count, decision='UNREVIEWED', excluded=0):
        return {'annotation_id': identity, 'line_id': line, 'image_sha256': 'image-'+line, 'sign_index': index, 'line_signs': count, 'line_excluded_signs': excluded, 'max_intersection_over_smaller': .25 if difficulty == 'COMPLEX' else 0, 'outside_parent_fraction': 0, 'nearest_gap_normalized': 0 if count > 1 else '', 'relative_area': 1, 'difficulty': difficulty, 'review_decision': decision, 'review_reverification': 'NOT_REVERIFIED' if decision == 'UNREVIEWED' else 'VERIFIED_BYTES'}

    def line(self, identity, staged, difficulty, status, excluded=0, rejected=0):
        return {'line_id': identity, 'image_sha256': 'image-'+identity, 'record_index': 0, 'line_index': 0, 'source_signs': staged+excluded, 'staged_signs': staged, 'excluded_signs': excluded, 'difficulty': difficulty, 'curriculum_status': status, 'box_area_sum_over_line_area': .5, 'accepted': 0, 'rejected': rejected, 'uncertain': 0, 'unreviewed': staged-rejected}

    def write_fixture(self):
        for path in self.source.iterdir():
            path.unlink()
        analysis.write_csv(self.source/'sign_metrics.csv', self.signs)
        analysis.write_csv(self.source/'line_metrics.csv', self.lines)
        for name in analysis.FILES[2:]:
            (self.source/name).write_text('fixture\n', encoding='utf-8')
        summary = {'experiment':'E05b', 'version':'1.0.0', 'trainingDataApproved':False, 'databaseImportApproved':False, 'staged_signs':len(self.signs), 'source_lines':len(self.lines), 'sign_difficulty':dict(Counter(r['difficulty'] for r in self.signs)), 'line_difficulty':dict(Counter(r['difficulty'] for r in self.lines)), 'curriculum_status':dict(Counter(r['curriculum_status'] for r in self.lines)), 'proposed_lines_by_difficulty':dict(Counter(r['difficulty'] for r in self.lines if r['curriculum_status']==analysis.PROPOSED)), 'review_decisions':dict(Counter(r['review_decision'] for r in self.signs if r['review_decision']!='UNREVIEWED')), 'verified_reviews_used':sum(r['review_reverification']=='VERIFIED_BYTES' for r in self.signs), 'blocked_reviews_excluded':sum(r['review_reverification']=='BLOCKED' for r in self.signs), 'excluded_source_signs':sum(r['excluded_signs'] for r in self.lines), 'input_hashes':{}, 'output_hashes':{name:analysis.sha((self.source/name).read_bytes()) for name in analysis.FILES}}
        (self.source/'summary.json').write_text(json.dumps(summary), encoding='utf-8')

    def test_band_edges(self):
        self.assertEqual(analysis.band(.05,.05,.3), 'EASY')
        self.assertEqual(analysis.band(.3,.05,.3), 'COMPLEX')
        self.assertEqual(analysis.band(.2,.05,.3), 'MODERATE')

    def test_nearest_rank(self):
        self.assertEqual(analysis.nearest_rank([0]*9+[2], .9), 0)
        self.assertEqual(analysis.nearest_rank([0]*9+[2], 1), 2)

    def test_methods_distinguish_single_outlier(self):
        signs = [self.sign('a', str(i), i, 'COMPLEX' if i==9 else 'EASY', 10) for i in range(10)]
        values = analysis.measures(self.lines[0], signs)
        self.assertEqual(values['maximum'], 'COMPLEX')
        self.assertEqual(values['mean'], 'EASY')
        self.assertEqual(values['proportional'], 'MODERATE')
        self.assertEqual(values['percentile_90'], 'EASY')

    def test_singleton(self):
        values = analysis.measures(self.lines[1], [self.sign('b','b1',0,'EASY',1)])
        self.assertEqual(values['proximity_component'],0)
        self.assertTrue(0 <= values['composite_score'] <= 1)

    def test_run_preserves_holds(self):
        summary = analysis.run(self.source,self.output)
        self.assertEqual((summary['proposed_lines'],summary['held_lines'],summary['proposed_signs']),(1,3,2))
        self.assertFalse(summary['trainingDataApproved'])
        with (self.output/'line_difficulty_comparison.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if row['curriculum_status'] != analysis.PROPOSED:
                self.assertTrue(all(row[m]=='HOLD' for m in analysis.METHODS))
        self.assertTrue(all(sum(v.values())==1 for v in summary['method_line_counts'].values()))
        for name,digest in summary['output_hashes'].items():
            self.assertEqual(analysis.sha((self.output/name).read_bytes()),digest)
        self.assertTrue((self.output/'report.html').is_file())

    def test_review_scope(self):
        _,lines,groups,_ = analysis.load_inputs(self.source)
        _,_,reviews,_,_ = analysis.analyse(lines,groups)
        for method in analysis.METHODS:
            self.assertEqual(sum(r['rejected'] for r in reviews if r['method']==method and r['scope']=='all_assessed'),1)
            self.assertEqual(sum(r['rejected'] for r in reviews if r['method']==method and r['scope']=='proposed_only'),0)

    def test_tampered_csv(self):
        with (self.source/'sign_metrics.csv').open('a') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(ValueError,'checksum'):
            analysis.run(self.source,self.output)
        self.assertFalse(self.output.exists())

    def test_duplicate_sign(self):
        self.signs.append(dict(self.signs[0]))
        self.write_fixture()
        with self.assertRaisesRegex(ValueError,'duplicate'):
            analysis.load_inputs(self.source)

    def test_reject_promoted_line(self):
        self.lines[1]['curriculum_status'] = analysis.PROPOSED
        self.write_fixture()
        with self.assertRaisesRegex(ValueError,'Eligibility'):
            analysis.load_inputs(self.source)

    def test_missing_line_member(self):
        self.signs.pop(0)
        self.write_fixture()
        with self.assertRaises(ValueError):
            analysis.load_inputs(self.source)

    def test_invalid_number(self):
        self.signs[0]['relative_area'] = 'nan'
        self.write_fixture()
        with self.assertRaises(ValueError):
            analysis.load_inputs(self.source)

    def test_no_overwrite(self):
        analysis.run(self.source,self.output)
        with self.assertRaises(FileExistsError):
            analysis.run(self.source,self.output)

    def test_nested_output(self):
        with self.assertRaisesRegex(ValueError,'outside'):
            analysis.run(self.source,self.source/'new')

    def test_reporting_escape(self):
        self.assertIn('&lt;script&gt;',reporting.table(['<script>'],[['<script>']]))
        self.assertNotIn('<script>',reporting.stacked_bars([('<script>',{'EASY':1})],analysis.STRATA))
        self.assertIn('0 lines',reporting.stacked_bars([('Empty',{})],analysis.STRATA))
        with self.assertRaises(ValueError):
            reporting.stacked_bars([('Invalid',{'EASY':-1})],analysis.STRATA)


if __name__ == '__main__':
    unittest.main()
