import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image

from pictoglyphml.experiments.pg_baselines import archaeological_cohort as cohort
from pictoglyphml.experiments.pg_baselines.__main__ import arguments, run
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
            self.records.append(observation)
        self.decisions = self.root / 'decisions.csv'
        self.holdout = self.root / 'holdout.csv'
        self.choices = [dict(occurrence_id=f'occ-{index}', label='A' if index != 1 else 'B', label_reviewer='Fixture reviewer', label_evidence='Independent fixture class review', training_approved='true', near_duplicates_reviewed='YES', duplicate_review_evidence='Fixture duplicate comparison', duplicate_cluster=f'cluster-{index}', sequence_id=f'sequence-{index}', context_reviewer='Fixture reviewer', context_evidence='Fixture catalogue entry') for index in range(3)]
        self.write_reviewed_fixture()

    def write_reviewed_fixture(self):
        revisions = {}
        for obs in self.records:
            obs['revision_sha256'] = self.revision({k: v for k, v in obs.items() if k != 'revision_sha256'})
            for sign in obs['occurrences']:
                revisions[sign['occurrence_id']] = obs['revision_sha256']
        for choice in self.choices:
            choice['revision_sha256'] = revisions[choice['occurrence_id']]
        path = self.export / 'observations.jsonl'
        path.write_text(''.join(json.dumps(o) + '\n' for o in self.records))
        common.json_write(self.export / 'manifest.json', {'observations_sha256': common.sha(path), 'review_gate_passed': True, 'release_review_sha256': 'fixture', 'training_approved': False})
        self.audit = [dict(observation_id=f'obs-{i}', revision_sha256=obs['revision_sha256'], duplicate_cluster=f'cluster-{i}', sequence_id=f'sequence-{i}', reviewer='Fixture reviewer', evidence='Fixture source and duplicate review', near_duplicates_reviewed='YES') for i, obs in enumerate(self.records)]
        self.holdout.unlink(missing_ok=True)
        common.csv_write(self.holdout, self.audit, cohort.HOLDOUT)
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

    def test_interpretation_allows_one_symbol_and_sparse_context_without_weakening_review(self):
        self.choices[1]['label'] = 'A'
        for obs in self.records[:2]:
            del obs['metadata']['trade_routes']
        self.records[2]['metadata'] = {}
        self.write_reviewed_fixture()
        output = self.root / 'interpretation'
        with redirect_stdout(io.StringIO()):
            cohort.main(['build', '--for-interpretation', '--observations', str(self.export), '--decisions', str(self.decisions),
                         '--holdout-audit', str(self.holdout), '--image-root', str(self.images), '--output', str(output)])
        report = cohort.validate_cohort(output)
        self.assertEqual(report['status'], cohort.INTERPRETATION_READY)
        coverage = report['context']['coverage']
        self.assertEqual(coverage['route']['train'], 0)
        self.assertEqual(coverage['location']['validation'], 0)
        self.assertEqual(len(common.read_csv(output / 'context.csv')), 2)
        with self.assertRaisesRegex(ValueError, 'two training labels'):
            development(output / 'manifest.csv', report['manifest_sha256'])
        self.choices[0]['context_evidence'] = ''
        self.write_choices()
        with self.assertRaisesRegex(ValueError, 'context needs'):
            cohort.prepare(self.export, self.decisions, self.holdout, self.images, self.root / 'bad', for_interpretation=True)

    def test_benchmark_names_the_target_and_keeps_direct_sign_data_out_of_features(self):
        self.records[0]['occurrences'][0]['metadata'] = {'style': dict(value='sign only', source='fixture', status='VERIFIED')}
        self.write_reviewed_fixture()
        output = self.root / 'cohort'
        result = cohort.prepare(self.export, self.decisions, self.holdout, self.images, output)
        report = run(arguments(['--manifest', str(output / 'manifest.csv'), '--release-sha256', result['manifest_sha256'],
                                '--context', str(output / 'context.csv'), '--context-sha256', result['context_sha256'],
                                '--image-root', str(output), '--output', str(self.root / 'paired')]))
        self.assertEqual(report['target']['field'], 'label')
        self.assertEqual(report['target']['meaning'], 'reviewed symbol identity')
        self.assertIn('sign only', (output / 'provenance.json').read_text())
        self.assertNotIn('sign only', (output / 'context.csv').read_text())
        self.assertEqual(set(report['context']['coverage']), {'midpoint', 'location', 'material', 'route'})

    def test_pending_crop_needs_a_new_review_and_evidence(self):
        self.records[0]['occurrences'][0]['review_status'] = 'PENDING'
        self.write_reviewed_fixture()
        template = self.root / 'review.csv'
        cohort.template(self.export, template, self.root / 'audit.csv')
        pending = next(row for row in common.read_csv(template) if row['occurrence_id'] == 'occ-0')
        self.assertEqual((pending['crop_reviewed'], pending['crop_evidence']), ('', ''))
        output = self.root / 'index'
        for reviewed, evidence in [('', ''), ('YES', ''), ('NO', 'invalid crop')]:
            self.choices[0].update(crop_reviewed=reviewed, crop_evidence=evidence)
            self.decisions.unlink()
            common.csv_write(self.decisions, self.choices, cohort.WITH_CROP_REVIEW)
            with self.assertRaisesRegex(ValueError, 'Explicit crop review'):
                cohort.associations(self.export, self.decisions, self.holdout, output)
        self.choices[0].update(crop_reviewed='YES', crop_evidence='fixture box checked')
        self.decisions.unlink()
        common.csv_write(self.decisions, self.choices, cohort.WITH_CROP_REVIEW)
        cohort.associations(self.export, self.decisions, self.holdout, output)
        found = cohort.lookup(output, 'A', evidence=True)
        self.assertEqual(found['evidence'][0]['label_review']['crop_evidence'], 'fixture box checked')

    def test_lookup_shows_only_the_requested_symbol_and_verifies_evidence(self):
        output = self.root / 'index'
        with redirect_stdout(io.StringIO()):
            cohort.main(['associations', '--observations', str(self.export), '--decisions', str(self.decisions),
                         '--holdout-audit', str(self.holdout), '--output', str(output)])
        with redirect_stdout(io.StringIO()) as stream:
            cohort.main(['lookup', '--index', str(output), '--symbol', 'A', '--evidence'])
        record = json.loads(stream.getvalue())
        self.assertEqual([r['occurrence_id'] for r in record['evidence']], ['occ-0'])
        self.assertTrue(all(r['symbol'] == 'A' for r in record['associations']))
        self.assertEqual(cohort.lookup(output, 'unseen')['occurrences'], 0)
        (output / 'symbol_evidence.jsonl').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            cohort.lookup(output, 'A')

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

    def test_symbol_associations_preserve_scope_and_count_distinct_reference_artefacts(self):
        for obs in self.records[:2]:
            del obs['metadata']['trade_routes']
        self.choices[1]['label'] = 'A'
        signs = self.records[0]['occurrences']
        signs[0]['bbox'] = [1, 1, 4, 9]
        signs.append(dict(signs[0], occurrence_id='occ-repeat', bbox=[5, 1, 9, 9]))
        self.choices.append(dict(self.choices[0], occurrence_id='occ-repeat'))
        signs[0]['metadata'] = {
            'material': dict(value='pigment', status='VERIFIED', source='fixture inspection', reviewer='Fixture reviewer'),
            'place': dict(value='tentative', status='UNCERTAIN', source='fixture notes'),
            'style': dict(value='hypothesis', status='MODEL_SUGGESTED', source='fixture model'),
        }
        self.write_reviewed_fixture()
        output = self.root / 'associations'
        cohort.associations(self.export, self.decisions, self.holdout, output)

        rows = common.read_csv(output / 'symbol_metadata.csv')
        materials = [r for r in rows if r['field'] == 'material']
        self.assertCountEqual([(r['symbol'], r['scope'], r['value'], r['status'], r['occurrences'], r['artefacts']) for r in materials], [
            ('A', 'observation', 'stone', 'SOURCE_RECORDED', '3', '2'),
            ('A', 'occurrence', 'pigment', 'VERIFIED', '1', '1'),
        ])
        self.assertFalse(any(r['field'] == 'trade_routes' or r['value'] in ('tentative', 'hypothesis') for r in rows))
        evidence = [json.loads(line) for line in (output / 'symbol_evidence.jsonl').read_text().splitlines()]
        self.assertCountEqual([item['occurrence_id'] for item in evidence], ['occ-0', 'occ-repeat', 'occ-1'])
        direct = next(item for item in evidence if item['occurrence_id'] == 'occ-0')
        self.assertEqual(direct['occurrence_metadata'], signs[0]['metadata'])
        self.assertEqual(direct['observation_metadata'], self.records[0]['metadata'])
        for key in ('observation_id', 'revision_sha256', 'artefact_id', 'inscription_id'):
            self.assertEqual(direct[key], self.records[0][key])

    def test_associations_reject_invalid_identity_reviews(self):
        output = self.root / 'associations'
        for key, value in [('occurrence_id', 'unknown'), ('revision_sha256', 'f' * 64), ('label_reviewer', 'unknown'), ('label_evidence', '')]:
            with self.subTest(field=key):
                original = self.choices[0][key]
                self.choices[0][key] = value
                self.write_choices()
                with self.assertRaises(ValueError):
                    cohort.associations(self.export, self.decisions, self.holdout, output)
                self.assertFalse(output.exists())
                self.choices[0][key] = original


if __name__ == '__main__':
    unittest.main()
