import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from pictoglyphml.experiments import curriculum_difficulty_analysis as curriculum
from pictoglyphml.experiments import dataset_partitioning as partitioning


class PartitioningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.spatial = self.root / 'spatial'
        self.spatial.mkdir()
        self.curriculum = self.root / 'curriculum'
        self.output = self.root / 'partition'
        self.lines = []
        self.signs = []
        for i, (image, difficulty, rejected) in enumerate([(1, 'EASY', False), (1, 'MODERATE', False), (2, 'EASY', False), (3, 'COMPLEX', False), (4, 'MODERATE', False), (1, 'EASY', True)]):
            image_hash = f'{image:064x}'
            key = str(i)
            self.lines.append({'line_id': key, 'image_sha256': image_hash, 'record_index': image, 'line_index': i, 'source_signs': 1, 'staged_signs': 1, 'excluded_signs': 0, 'difficulty': difficulty, 'curriculum_status': 'HOLD_GEOMETRY_REVIEW' if rejected else curriculum.PROPOSED, 'box_area_sum_over_line_area': .5, 'accepted': 0, 'rejected': int(rejected), 'uncertain': 0, 'unreviewed': int(not rejected)})
            self.signs.append({'annotation_id': key, 'line_id': key, 'image_sha256': image_hash, 'sign_index': 0, 'line_signs': 1, 'line_excluded_signs': 0, 'max_intersection_over_smaller': .25 if difficulty == 'COMPLEX' else 0, 'outside_parent_fraction': 0, 'nearest_gap_normalized': '', 'relative_area': 1, 'difficulty': difficulty, 'review_decision': 'REJECT' if rejected else 'UNREVIEWED', 'review_reverification': 'VERIFIED_BYTES' if rejected else 'NOT_REVERIFIED'})
        curriculum.write_csv(self.spatial / 'line_metrics.csv', self.lines)
        curriculum.write_csv(self.spatial / 'sign_metrics.csv', self.signs)
        for name in curriculum.FILES[2:]:
            (self.spatial / name).write_text('fixture\n', encoding='utf-8')
        summary = {'experiment': 'E05b', 'version': '1.0.0', 'trainingDataApproved': False, 'databaseImportApproved': False, 'staged_signs': len(self.signs), 'source_lines': len(self.lines), 'sign_difficulty': dict(Counter(r['difficulty'] for r in self.signs)), 'line_difficulty': dict(Counter(r['difficulty'] for r in self.lines)), 'curriculum_status': dict(Counter(r['curriculum_status'] for r in self.lines)), 'proposed_lines_by_difficulty': dict(Counter(r['difficulty'] for r in self.lines if r['curriculum_status'] == curriculum.PROPOSED)), 'review_decisions': {'REJECT': 1}, 'verified_reviews_used': 1, 'blocked_reviews_excluded': 0, 'excluded_source_signs': 0, 'input_hashes': {}, 'output_hashes': {name: curriculum.sha((self.spatial / name).read_bytes()) for name in curriculum.FILES}}
        (self.spatial / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
        curriculum.run(self.spatial, self.curriculum)

    def inputs(self):
        return partitioning.read_inputs(self.spatial, self.curriculum)

    def test_group_isolation(self):
        detail, proposed, _ = self.inputs()
        assignment, metrics, _ = partitioning.plan(proposed)
        rows = partitioning.build_rows(detail, assignment)
        self.assertEqual(rows[0]['partition'], rows[1]['partition'])
        self.assertEqual(rows[5]['partition'], 'HOLD')
        self.assertEqual(sum(r['image_hashes'] for r in metrics), 4)
        self.assertEqual(sum(r['lines'] for r in metrics), 5)
        self.assertEqual(len({r['partition'] for r in metrics}), 3)
        for row in rows:
            if row['partition'] != 'train':
                self.assertEqual(row['training_introduction_stage'], '')

    def test_determinism(self):
        _, proposed, _ = self.inputs()
        self.assertEqual(partitioning.plan(proposed), partitioning.plan(list(reversed(proposed))))

    def test_stage(self):
        for maximum, proportional, expected in [('EASY', 'EASY', 1), ('COMPLEX', 'EASY', 2), ('MODERATE', 'MODERATE', 3), ('COMPLEX', 'COMPLEX', 4)]:
            self.assertEqual(partitioning.stage({'maximum': maximum, 'proportional': proportional}), expected)
        with self.assertRaises(ValueError):
            partitioning.stage({'maximum': 'EASY', 'proportional': 'COMPLEX'})

    def test_too_few_groups(self):
        _, proposed, _ = self.inputs()
        with self.assertRaisesRegex(ValueError, 'three'):
            partitioning.plan(proposed[:2])

    def test_invalid_trials(self):
        _, proposed, _ = self.inputs()
        with self.assertRaises(ValueError):
            partitioning.plan(proposed, trials=0)

    def test_tampered_curriculum(self):
        with (self.curriculum / 'line_difficulty_comparison.csv').open('a') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.inputs()

    def test_tampered_spatial(self):
        with (self.spatial / 'sign_metrics.csv').open('a') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.inputs()

    def test_rehashed_promoted_line(self):
        path = self.curriculum / 'line_difficulty_comparison.csv'
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        rows[-1]['curriculum_status'] = curriculum.PROPOSED
        path.unlink()
        curriculum.write_csv(path, rows)
        summary_path = self.curriculum / 'summary.json'
        summary = json.loads(summary_path.read_text())
        summary['output_hashes'][path.name] = curriculum.sha(path.read_bytes())
        summary_path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, 'curriculum_status mismatch'):
            self.inputs()

    def test_run_and_no_overwrite(self):
        summary = partitioning.run(self.spatial, self.curriculum, self.output)
        self.assertFalse(summary['trainingDataApproved'])
        self.assertFalse(summary['databaseImportApproved'])
        self.assertEqual(summary['held_lines'], 1)
        self.assertEqual(summary['cumulative_training_lines'][-1], summary['partitions'][0]['lines'])
        for name, digest in summary['output_hashes'].items():
            self.assertEqual(curriculum.sha((self.output / name).read_bytes()), digest)
        with self.assertRaises(FileExistsError):
            partitioning.run(self.spatial, self.curriculum, self.output)

    def test_nested_output(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            partitioning.run(self.spatial, self.curriculum, self.spatial / 'new')


if __name__ == '__main__':
    unittest.main()
