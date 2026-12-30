import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from pictoglyphml.experiments.pg_baselines import archaeological_cohort as cohort
from pictoglyphml.experiments.pg_baselines.inputs import development, reviewed_context
from pictoglyphml.experiments.pg_extended_research import common


class ArchaeologicalCohort(unittest.TestCase):
    @staticmethod
    def revision(observation):
        import hashlib
        return hashlib.sha256(json.dumps(observation, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.images = self.root / 'source'
        self.images.mkdir()
        self.export = self.root / 'reviewed'
        self.export.mkdir()
        self.records = []
        for index, part in enumerate(('reference', 'reference', 'validation', 'test')):
            path = self.images / f'{index}.png'
            Image.new('RGB', (10, 10), (index * 50, 25, 10)).save(path)
            observation = dict(schema_version=1, observation_id=f'obs-{index}', artefact_id=f'art-{index}', inscription_id=f'ins-{index}', partition=part, grouping_status='REVIEWED', review={'rights_reviewed': 'YES', 'rights_evidence': 'fixture rights', 'boxes_reviewed': 'YES'}, source_image={'image_path': path.name, 'image_sha256': common.sha(path), 'split_group': f'page-{index}'}, source_lines=[], metadata={key: {'value': value, 'status': 'SOURCE_RECORDED', 'source': 'fixture catalogue'} for key, value in {'place': 'Site A', 'material': 'stone', 'trade_routes': 'Route A', 'date_from': -2000, 'date_to': -1900}.items()}, occurrences=[{'occurrence_id': f'occ-{index}', 'bbox': [1, 1, 9, 9], 'review_status': 'BOX_REVIEW_AT_GROUP_LEVEL', 'source_assertion': {'catalogue_code': 'unverified'}}], reading_order=None, geometry_eligible=True)
            observation['revision_sha256'] = self.revision(observation)
            self.records.append(observation)
        path = self.export / 'observations.jsonl'
        path.write_text(''.join(json.dumps(o) + '\n' for o in self.records))
        common.json_write(self.export / 'manifest.json', {'observations_sha256': common.sha(path), 'review_gate_passed': True, 'release_review_sha256': 'fixture', 'training_approved': False})
        self.decisions = self.root / 'decisions.csv'
        self.holdout = self.root / 'holdout.csv'
        self.audit = [dict(observation_id=f'obs-{i}', revision_sha256=obs['revision_sha256'], duplicate_cluster=f'cluster-{i}', sequence_id=f'sequence-{i}', reviewer='Fixture reviewer', evidence='Fixture source and duplicate review', near_duplicates_reviewed='YES') for i, obs in enumerate(self.records)]
        common.csv_write(self.holdout, self.audit, cohort.HOLDOUT)
        self.choices = [dict(occurrence_id=f'occ-{index}', revision_sha256=self.records[index]['revision_sha256'], label='A' if index != 1 else 'B', label_reviewer='Fixture reviewer', label_evidence='Independent fixture class review', training_approved='true', near_duplicates_reviewed='YES', duplicate_review_evidence='Fixture duplicate comparison', duplicate_cluster=f'cluster-{index}', sequence_id=f'sequence-{index}', context_reviewer='Fixture reviewer', context_evidence='Fixture catalogue entry') for index in range(3)]
        self.write_choices()

    def write_choices(self):
        if self.decisions.exists():
            self.decisions.unlink()
        common.csv_write(self.decisions, self.choices, cohort.DECISIONS)

    def test_build_is_compatible_and_auditable(self):
        output = self.root / 'cohort'
        result = cohort.prepare(self.export, self.decisions, self.holdout, self.images, output)
        self.assertEqual((result['train'], result['validation']), (2, 1))
        self.assertEqual(result['decisions_sha256'], common.sha(self.decisions))
        self.assertEqual(cohort.validate_cohort(output), result)
        train, validation = development(output / 'manifest.csv', result['manifest_sha256'])
        self.assertEqual(len(reviewed_context(output / 'context.csv', result['context_sha256'], train + validation)), 3)
        self.assertEqual(len(list((output / 'images').rglob('*.png'))), 3)
        self.assertNotIn('occ-3', (output / 'manifest.csv').read_text())
        self.assertEqual(len(json.loads((output / 'provenance.json').read_text())['records']), 3)
        self.assertEqual(cohort.template(self.export, self.root / 'template.csv', self.root / 'holdout-template.csv'), 3)
        with (self.root / 'template.csv').open() as stream:
            self.assertTrue(all(r['training_approved'] == '' for r in csv.DictReader(stream)))
        with (self.root / 'holdout-template.csv').open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 4)

    def test_refuses_unapproved_stale_and_test(self):
        for key, value in (('training_approved', 'false'), ('revision_sha256', '0' * 64), ('near_duplicates_reviewed', ''), ('label_evidence', '')):
            with self.subTest(key=key):
                original = self.choices[0][key]
                self.choices[0][key] = value
                self.write_choices()
                with self.assertRaises(ValueError):
                    cohort.prepare(self.export, self.decisions, self.holdout, self.images, self.root / 'cohort')
                self.assertFalse((self.root / 'cohort').exists())
                self.choices[0][key] = original
        self.choices.append(dict(self.choices[0], occurrence_id='occ-3', revision_sha256=self.records[3]['revision_sha256']))
        self.write_choices()
        with self.assertRaisesRegex(ValueError, 'Reserved test'):
            cohort.prepare(self.export, self.decisions, self.holdout, self.images, self.root / 'cohort')

    def test_refuses_partition_alias_and_source_tampering(self):
        self.choices[2]['duplicate_cluster'] = self.choices[0]['duplicate_cluster']
        self.write_choices()
        with self.assertRaisesRegex(ValueError, 'differs from observation holdout audit'):
            cohort.prepare(self.export, self.decisions, self.holdout, self.images, self.root / 'cohort')
        self.choices[2]['duplicate_cluster'] = 'cluster-2'
        self.write_choices()
        (self.images / '0.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            cohort.prepare(self.export, self.decisions, self.holdout, self.images, self.root / 'cohort')
        self.assertFalse((self.root / 'cohort').exists())

    def test_refuses_unreviewed_context_and_unsupported_release(self):
        self.choices[0]['context_evidence'] = ''
        self.write_choices()
        with self.assertRaisesRegex(ValueError, 'context needs'):
            cohort.prepare(self.export, self.decisions, self.holdout, self.images, self.root / 'cohort')
        self.choices[0]['context_evidence'] = 'Fixture catalogue entry'
        self.choices[2]['label'] = 'C'
        self.write_choices()
        with self.assertRaisesRegex(ValueError, 'supported validation'):
            cohort.prepare(self.export, self.decisions, self.holdout, self.images, self.root / 'cohort')

    def test_holdout_cluster_conflict_and_stale_review(self):
        self.audit[3]['duplicate_cluster'] = self.audit[0]['duplicate_cluster']
        self.holdout.unlink()
        common.csv_write(self.holdout, self.audit, cohort.HOLDOUT)
        with self.assertRaisesRegex(ValueError, 'Cross-partition duplicate_cluster'):
            cohort.prepare(self.export, self.decisions, self.holdout, self.images, self.root / 'cohort')


if __name__ == '__main__':
    unittest.main()
