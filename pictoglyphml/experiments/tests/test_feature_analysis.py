"""Check the statistics, frozen inputs and queued execution."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from pictoglyphml.experiments import curriculum_difficulty_analysis as curriculum
from pictoglyphml.experiments import dataset_partitioning as partitioning
from pictoglyphml.experiments import experiment_queue as queue
from pictoglyphml.experiments import experiment_worker as worker
from pictoglyphml.experiments import feature_analysis as analysis


class StatisticsTests(unittest.TestCase):
    def test_pearson_perfect_negative(self):
        n, value, status = analysis.correlation(np.array([1, 2, 3]), np.array([6, 4, 2]), 'pearson')
        self.assertEqual((n, status), (3, 'OK'))
        self.assertAlmostEqual(value, -1)

    def test_spearman_ties(self):
        np.testing.assert_array_equal(analysis.average_ranks(np.array([4, 1, 1, 8])), [3, 1.5, 1.5, 4])
        n, value, status = analysis.correlation(np.array([1, 1, 2, 3]), np.array([0, 2, 4, 6]), 'spearman')
        self.assertEqual((n, status), (4, 'OK'))
        self.assertAlmostEqual(value, 4.5 / np.sqrt(4.5*5))

    def test_pairwise_missing(self):
        n, value, status = analysis.correlation(np.array([1, 2, np.nan, 4]), np.array([2, 4, 7, 8]), 'pearson')
        self.assertEqual((n, status), (3, 'OK'))
        self.assertAlmostEqual(value, 1)

    def test_undefined_correlations(self):
        self.assertEqual(analysis.correlation(np.ones(4), np.arange(4), 'pearson'), (4, None, 'CONSTANT_FEATURE'))
        self.assertEqual(analysis.correlation(np.array([1, np.nan]), np.array([1, 2]), 'spearman'), (1, None, 'INSUFFICIENT_PAIRS'))

    def test_matrix_missing_and_invalid(self):
        values = analysis.matrix([{'x': ''}, {'x': '0'}], ('x',))
        self.assertTrue(np.isnan(values[0, 0]))
        self.assertEqual(values[1, 0], 0)
        for value in ('nan', 'inf', '-inf'):
            with self.assertRaises(ValueError):
                analysis.matrix([{'x': value}], ('x',))

    def test_vif_orthogonal(self):
        values = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        rows = analysis.variance_inflation(values, ('a', 'b'), 'sign')
        for row in rows:
            self.assertAlmostEqual(row['vif'], 1)
            self.assertEqual(row['design_rank'], 2)

    def test_vif_known_two_predictors(self):
        x, y = np.array([1, 2, 4, 8, 16]), np.array([2, 3, 3, 9, 14])
        _, r, _ = analysis.correlation(x, y, 'pearson')
        rows = analysis.variance_inflation(np.column_stack((x, y)), ('a', 'b'), 'line')
        for row in rows:
            self.assertAlmostEqual(row['vif'], 1/(1-r*r))

    def test_vif_exact_dependence_and_constant(self):
        x, y = np.arange(8), np.array([0, 1, 0, 1, 0, 1, 0, 1])
        rows = analysis.variance_inflation(np.column_stack((x, y, x+y, np.ones(8))), ('a', 'b', 'sum', 'constant'), 'line')
        self.assertEqual([r['status'] for r in rows], ['PERFECT_OR_NEAR_LINEAR_DEPENDENCE']*3+['CONSTANT_FEATURE'])
        self.assertTrue(all(r['vif'] is None and r['design_rank'] == 2 for r in rows))

    def test_vif_complete_cases(self):
        values = np.array([[1, 2], [2, 3], [3, 2], [4, 6], [5, np.nan]])
        rows = analysis.variance_inflation(values, ('a', 'b'), 'line')
        self.assertTrue(all(r['complete_rows'] == 4 and r['excluded_rows'] == 1 for r in rows))
        self.assertTrue(all(r['status'] == 'INSUFFICIENT_COMPLETE_ROWS' for r in analysis.variance_inflation(values[:2], ('a', 'b'), 'line')))


class FeatureIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.spatial = self.root / 'spatial'
        self.spatial.mkdir()
        self.partitions = self.root / 'partitions'
        self.output = self.root / 'output'
        lines, signs = [], []
        for i in range(8):
            key, image = str(i), f'{i+1:064x}'
            held = i == 7
            lines.append(dict.fromkeys(analysis.FIELDS['line'], 0) | dict(line_id=key, image_sha256=image, record_index=i, line_index=0, source_signs=1, staged_signs=1, excluded_signs=0, box_area_sum_over_line_area=.5, signs_per_megapixel=10+i, overlap_pair_fraction='', min_normalized_gap='', difficulty='EASY', curriculum_status='HOLD_GEOMETRY_REVIEW' if held else curriculum.PROPOSED, accepted=0, rejected=int(held), uncertain=0, unreviewed=int(not held)))
            signs.append(dict.fromkeys(analysis.FIELDS['sign'], 0) | dict(annotation_id=key, line_id=key, image_sha256=image, sign_index=0, line_signs=1, line_excluded_signs=0, relative_area=1, nearest_gap_px='', nearest_gap_normalized='', difficulty='EASY', review_decision='REJECT' if held else 'UNREVIEWED', review_reverification='VERIFIED_BYTES' if held else 'NOT_REVERIFIED'))
        curriculum.write_csv(self.spatial/'line_metrics.csv', lines)
        curriculum.write_csv(self.spatial/'sign_metrics.csv', signs)
        for name in curriculum.FILES[2:]:
            (self.spatial/name).write_text('fixture\n', encoding='utf-8')
        summary = dict(experiment='E05b', version='1.0.0', trainingDataApproved=False, databaseImportApproved=False, staged_signs=8, source_lines=8, sign_difficulty={'EASY':8}, line_difficulty={'EASY':8}, curriculum_status=dict(Counter(r['curriculum_status'] for r in lines)), proposed_lines_by_difficulty={'EASY':7}, review_decisions={'REJECT':1}, verified_reviews_used=1, blocked_reviews_excluded=0, excluded_source_signs=0, input_hashes={}, output_hashes={n:curriculum.sha((self.spatial/n).read_bytes()) for n in curriculum.FILES})
        (self.spatial/'summary.json').write_text(json.dumps(summary), encoding='utf-8')
        curriculum.run(self.spatial, self.root/'curriculum')
        partitioning.run(self.spatial, self.root/'curriculum', self.partitions, trials=16)

    def test_run_and_no_overwrite(self):
        summary = analysis.run(self.spatial, self.partitions, self.output)
        self.assertFalse(summary['trainingDataApproved'])
        self.assertEqual({(r['scope'], r['level']):r['rows'] for r in summary['coverage']}, {('all','line'):8, ('all','sign'):8, ('train','line'):5, ('train','sign'):5})
        self.assertTrue(all(r['scope']=='train' for r in summary['training_vif']))
        self.assertEqual(len(summary['training_vif']), 15)
        for name, digest in summary['output_hashes'].items():
            self.assertEqual(curriculum.sha((self.output/name).read_bytes()), digest)
        with self.assertRaises(FileExistsError):
            analysis.run(self.spatial, self.partitions, self.output)

    def test_tampered_plan(self):
        with (self.partitions/'line_partition_plan.csv').open('a') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            analysis.run(self.spatial, self.partitions, self.output)
        self.assertFalse(self.output.exists())

    def test_queue_execution(self):
        jobs = queue.ExperimentQueue(self.root/'state')
        job = jobs.submit('feature-analysis', {'spatial': self.spatial, 'partitions': self.partitions})
        worker.run(jobs)
        result = jobs.get(job['id'])
        self.assertEqual(result['status'], 'SUCCEEDED', result)
        self.assertTrue((Path(result['directory'])/'results'/'report.html').exists())


if __name__ == '__main__':
    unittest.main()
