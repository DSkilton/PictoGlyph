import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from pictoglyphml.experiments import dataset_profiler as profiler
from pictoglyphml.experiments import experiment_queue as queue
from pictoglyphml.experiments import experiment_worker as worker
from pictoglyphml.experiments import curriculum_difficulty_analysis as upstream


class DatasetProfilerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root/'input'
        self.source.mkdir()
        self.output = self.root/'output'
        signs = []
        for i in range(2):
            signs.append(dict.fromkeys(profiler.SIGN_FIELDS,'0') | dict(annotation_id=str(i),line_id='a',image_sha256='a'*64,sign_index=str(i),line_signs='2',line_excluded_signs='0',relative_area='1',difficulty='MODERATE',review_decision='UNREVIEWED',review_reverification='NOT_REVERIFIED'))
        lines = [dict.fromkeys(profiler.LINE_FIELDS,'0') | dict(line_id='a',image_sha256='a'*64,source_signs='2',staged_signs='2',excluded_signs='0',difficulty='MODERATE',curriculum_status=upstream.PROPOSED,accepted='0',rejected='0',uncertain='0',unreviewed='2'),dict.fromkeys(profiler.LINE_FIELDS,'') | dict(line_id='b',image_sha256='',source_signs='1',staged_signs='0',excluded_signs='1',difficulty='NOT_ASSESSED',curriculum_status='HOLD_NO_ELIGIBLE_SIGNS',accepted='0',rejected='0',uncertain='0',unreviewed='0')]
        upstream.write_csv(self.source/'sign_metrics.csv',signs)
        upstream.write_csv(self.source/'line_metrics.csv',lines)
        for name in upstream.FILES[2:]:
            (self.source/name).write_text('fixture\n')
        summary = dict(experiment='E05b',version='1.0.0',trainingDataApproved=False,databaseImportApproved=False,staged_signs=2,source_lines=2,sign_difficulty={'MODERATE':2},line_difficulty={'MODERATE':1,'NOT_ASSESSED':1},curriculum_status={upstream.PROPOSED:1,'HOLD_NO_ELIGIBLE_SIGNS':1},proposed_lines_by_difficulty={'MODERATE':1},review_decisions={},verified_reviews_used=0,blocked_reviews_excluded=0,excluded_source_signs=1,output_hashes={n:upstream.sha((self.source/n).read_bytes()) for n in upstream.FILES})
        (self.source/'summary.json').write_text(json.dumps(summary))

    def test_missing_not_zero(self):
        result = profiler.numeric_profile([{'x':v} for v in ('','0','2','4')],'x')
        self.assertEqual((result['missing'],result['zeros'],result['median']),(1,1,2))

    def test_quantile_and_outliers(self):
        result = profiler.numeric_profile([{'x':str(v)} for v in (0,1,1,2,100)],'x')
        self.assertEqual(result['above_fence'],1)
        self.assertEqual(result['q1'],1)

    def test_nonfinite(self):
        for value in ('nan','inf','-1'):
            with self.assertRaises(ValueError):
                profiler.numeric_profile([{'x':value}],'x')

    def test_empty(self):
        result = profiler.numeric_profile([{'x':''}],'x')
        self.assertIsNone(result['median'])
        self.assertEqual(result['missing'],1)

    def test_histogram_boundaries(self):
        self.assertEqual([n for _,n in profiler.histogram([0,1,2,3],[1,2,3])],[1,1,1,1])

    def test_blank_hash_excluded(self):
        result = profiler.concentration(Counter({'':5,'a'*64:2,'b'*64:2}))
        self.assertEqual((result['groups'],result['rows_without_hash'],result['largest_share'],result['effective_groups']),(2,5,.5,2))

    def test_invalid_hash(self):
        with self.assertRaises(ValueError):
            profiler.concentration(Counter({'bad':1}))

    def test_run(self):
        summary = profiler.run(self.source,self.output)
        self.assertFalse(summary['trainingDataApproved'])
        self.assertEqual(summary['group_concentration'][0]['rows_without_hash'],1)
        self.assertEqual(summary['group_concentration'][2]['rows'],1)
        for name,digest in summary['output_hashes'].items():
            self.assertEqual(upstream.sha((self.output/name).read_bytes()),digest)
        with self.assertRaises(FileExistsError):
            profiler.run(self.source,self.output)

    def test_tampered_input(self):
        with (self.source/'line_metrics.csv').open('a') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(ValueError,'checksum'):
            profiler.run(self.source,self.output)
        self.assertFalse(self.output.exists())

    def test_queue_integration(self):
        jobs = queue.ExperimentQueue(self.root/'state')
        job = jobs.submit('dataset-profile',{'input':self.source})
        worker.run(jobs)
        result = jobs.get(job['id'])
        self.assertEqual(result['status'],'SUCCEEDED',result)
        self.assertTrue((Path(result['directory'])/'results'/'report.html').exists())


if __name__ == '__main__':
    unittest.main()
