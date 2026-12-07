"""Check label joins, balance calculations and queue execution."""

import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from pictoglyphml.experiments import curriculum_difficulty_analysis as curriculum
from pictoglyphml.experiments import dataset_partitioning as partitioning
from pictoglyphml.experiments import dataset_balance_analysis as balance
from pictoglyphml.experiments import experiment_queue as queue
from pictoglyphml.experiments import experiment_worker as worker


class BalanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pilot = self.root / 'pilot'
        self.spatial = self.root / 'spatial'
        self.curriculum = self.root / 'curriculum'
        self.partitions = self.root / 'partitions'
        self.output = self.root / 'output'
        self.pilot.mkdir()
        self.spatial.mkdir()
        self.lines, self.signs, self.records = [], [], []
        for i, (image, label, held) in enumerate([(1, 'A1', False), (1, 'A1', False), (2, 'B1', False), (3, 'C1', False), (4, 'D1', False), (1, 'E1', True)]):
            image_hash = f'{image:064x}'
            source_hash = 'a'*64
            identity = str(i)
            self.lines.append({'line_id': identity, 'annotation_sha256': source_hash, 'image_sha256': image_hash, 'record_index': image, 'line_index': i, 'source_signs': 1, 'staged_signs': 1, 'excluded_signs': 0, 'difficulty': 'EASY', 'curriculum_status': 'HOLD_GEOMETRY_REVIEW' if held else curriculum.PROPOSED, 'box_area_sum_over_line_area': .5, 'accepted': 0, 'rejected': int(held), 'uncertain': 0, 'unreviewed': int(not held)})
            self.signs.append({'annotation_id': identity, 'line_id': identity, 'image_sha256': image_hash, 'sign_index': 0, 'line_signs': 1, 'line_excluded_signs': 0, 'max_intersection_over_smaller': 0, 'outside_parent_fraction': 0, 'nearest_gap_normalized': '', 'relative_area': 1, 'difficulty': 'EASY', 'review_decision': 'REJECT' if held else 'UNREVIEWED', 'review_reverification': 'VERIFIED_BYTES' if held else 'NOT_REVERIFIED'})
            self.records.append({'annotation_id': identity, 'dataset': 'MEH', 'image': {'sha256': image_hash}, 'source': {'sha256': source_hash, 'record_index': image, 'line_index': i, 'sign_index': 0, 'manifest_sha256': 'b'*64, 'source_label': 'Hieroglyph', 'gardiner': label, 'raw_annotation': {'label': 'Hieroglyph', 'text': label}}, 'source_label_status': 'SOURCE_PROVIDED_UNVERIFIED', 'trainingDataApproved': False, 'databaseImportApproved': False})
        stage = self.pilot / 'staged_annotations.jsonl'
        stage.write_text(''.join(json.dumps(r)+'\n' for r in self.records), encoding='utf-8')
        pilot_summary = {'version': '1.1.0', 'trainingDataApproved': False, 'databaseImportApproved': False, 'eligible_signs': len(self.records), 'stage_sha256': balance.sha(stage.read_bytes()), 'manifest_sha256': 'b'*64, 'packet_sha256': 'c'*64, 'code_sha256': 'd'*64}
        p = self.pilot / 'summary.json'
        p.write_text(json.dumps(pilot_summary), encoding='utf-8')
        self.upstream = {'pilot_summary_sha256': balance.sha(p.read_bytes()), 'pilot_code_sha256': pilot_summary['code_sha256'], **{k: pilot_summary[k] for k in ('stage_sha256', 'manifest_sha256', 'packet_sha256')}}
        curriculum.write_csv(self.spatial / 'line_metrics.csv', self.lines)
        curriculum.write_csv(self.spatial / 'sign_metrics.csv', self.signs)
        for name in curriculum.FILES[2:]:
            (self.spatial / name).write_text('fixture\n', encoding='utf-8')
        summary = {'experiment': 'E05b', 'version': '1.0.0', 'trainingDataApproved': False, 'databaseImportApproved': False, 'staged_signs': len(self.signs), 'source_lines': len(self.lines), 'sign_difficulty': {'EASY': 6}, 'line_difficulty': {'EASY': 6}, 'curriculum_status': dict(Counter(r['curriculum_status'] for r in self.lines)), 'proposed_lines_by_difficulty': {'EASY': 5}, 'review_decisions': {'REJECT': 1}, 'verified_reviews_used': 1, 'blocked_reviews_excluded': 0, 'excluded_source_signs': 0, 'input_hashes': self.upstream, 'output_hashes': {name: balance.sha((self.spatial / name).read_bytes()) for name in curriculum.FILES}}
        (self.spatial / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
        curriculum.run(self.spatial, self.curriculum)
        partitioning.run(self.spatial, self.curriculum, self.partitions, trials=16)

    def run_analysis(self):
        return balance.run(self.pilot, self.spatial, self.partitions, self.output)

    def inputs(self):
        _, lines, groups, hashes = curriculum.load_inputs(self.spatial)
        plan, _ = balance.read_partitions(self.partitions, lines, groups, hashes, self.upstream)
        return lines, groups, plan

    def test_counts_and_holds(self):
        summary = self.run_analysis()
        metrics = {r['scope']: r for r in summary['scope_metrics']}
        self.assertEqual((metrics['all']['signs'], metrics['all']['classes']), (6, 5))
        self.assertEqual(metrics['proposed']['signs'], 5)
        self.assertEqual(metrics['held']['signs'], 1)
        self.assertEqual(metrics['all']['singletons'], 4)
        self.assertEqual(summary['classes_excluded_entirely_from_proposed'], 1)
        self.assertFalse(summary['trainingDataApproved'])
        for name, digest in summary['output_hashes'].items():
            self.assertEqual(balance.sha((self.output / name).read_bytes()), digest)

    def test_known_imbalance(self):
        _, metrics, coverage = balance.analyse([('A1', 'a', 'l1', 'train'), ('A1', 'a', 'l1', 'train'), ('B1', 'b', 'l2', 'test'), ('C1', 'c', 'l3', 'validation')])
        self.assertAlmostEqual(metrics[0]['effective_classes'], 16/6)
        self.assertEqual(metrics[0]['max_min_ratio'], 2)
        self.assertEqual(metrics[0]['single_image_classes'], 3)
        self.assertTrue(coverage[1]['test_absent_from_train'])
        self.assertTrue(coverage[2]['validation_absent_from_train'])

    def test_exact_labels_and_escaped_html(self):
        freq, metrics, coverage = balance.analyse([('A1', 'a', 'l1', 'train'), ('A1 ', 'a', 'l2', 'train'), ('<script>', 'b', 'l3', 'test')])
        self.assertEqual(metrics[0]['classes'], 3)
        html = balance.render(metrics, freq, coverage)
        self.assertNotIn('<script>', html)
        self.assertIn('&lt;script&gt;', html)

    def test_tampered_stage(self):
        with (self.pilot / 'staged_annotations.jsonl').open('a') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.run_analysis()
        self.assertFalse(self.output.exists())

    def test_tampered_plan(self):
        with (self.partitions / 'line_partition_plan.csv').open('a') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.run_analysis()

    def test_rehashed_held_line_promotion(self):
        path = self.partitions / 'line_partition_plan.csv'
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        rows[-1]['partition'] = 'train'
        path.unlink()
        curriculum.write_csv(path, rows)
        summary_path = self.partitions / 'summary.json'
        summary = json.loads(summary_path.read_text())
        summary['output_hashes'][path.name] = balance.sha(path.read_bytes())
        summary_path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, 'Held line'):
            self.run_analysis()

    def test_rehashed_image_leak(self):
        path = self.partitions / 'line_partition_plan.csv'
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        rows[1]['partition'] = 'test' if rows[0]['partition'] != 'test' else 'train'
        path.unlink()
        curriculum.write_csv(path, rows)
        summary_path = self.partitions / 'summary.json'
        summary = json.loads(summary_path.read_text())
        summary['output_hashes'][path.name] = balance.sha(path.read_bytes())
        summary_path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, 'Image crosses'):
            self.run_analysis()

    def test_wrong_source_coordinate(self):
        lines, groups, plan = self.inputs()
        self.records[0]['source']['line_index'] = 99
        with self.assertRaisesRegex(ValueError, 'coordinate mismatch'):
            list(balance.join_records({r['annotation_id']: r for r in self.records}, lines, groups, plan, self.upstream))

    def test_wrong_source_label(self):
        lines, groups, plan = self.inputs()
        self.records[0]['source']['gardiner'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'source label'):
            list(balance.join_records({r['annotation_id']: r for r in self.records}, lines, groups, plan, self.upstream))

    def test_missing_membership(self):
        lines, groups, plan = self.inputs()
        with self.assertRaisesRegex(ValueError, 'membership'):
            list(balance.join_records({}, lines, groups, plan, self.upstream))

    def test_no_overwrite_or_nested_output(self):
        self.run_analysis()
        with self.assertRaises(FileExistsError):
            self.run_analysis()
        with self.assertRaisesRegex(ValueError, 'outside'):
            balance.run(self.pilot, self.spatial, self.partitions, self.pilot / 'new')

    def test_worker(self):
        jobs = queue.ExperimentQueue(self.root / 'state')
        job = jobs.submit('dataset-balance', {'pilot': self.pilot, 'spatial': self.spatial, 'partitions': self.partitions})
        worker.run(jobs)
        result = jobs.get(job['id'])
        self.assertEqual(result['status'], 'SUCCEEDED')
        summary = json.loads((Path(job['directory']) / 'results/summary.json').read_text())
        self.assertEqual(summary['scope_metrics'][0]['signs'], 6)


if __name__ == '__main__':
    unittest.main()
