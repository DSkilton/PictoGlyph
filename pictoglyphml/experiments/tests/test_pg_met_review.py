import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from pictoglyphml.experiments import pg_met_review as met, pg_observations as o, pg_research_common as c


class MuseumReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / 'data'
        self.images = self.root / 'met-pilot/images/generic'
        self.images.mkdir(parents=True)
        self.cat = self.root / met.CATALOGUE
        self.cat.parent.mkdir(parents=True)
        self.catalogue = [self.record(1, 'Stela', '12.1.1'), self.record(2, 'Papyrus', '12.1.2'), self.record(3, 'Vase', '12.1.3'), self.record(4, 'Stela', '12.1.4', False)]
        self.cat.write_text(''.join(json.dumps(x) + '\n' for x in self.catalogue))
        self.manifest = self.root / 'met-pilot/downloads.jsonl'
        self.out = self.base / 'queue'

    def record(self, key, title, accession, rights=True):
        return {'objectId': key, 'publicDomainReportedByCsv': rights, 'metadata': {'Department': 'Egyptian Art', 'Title': title, 'Object Number': accession, 'Medium': 'stone', 'Object Date': '1000 BCE', 'Object Begin Date': '-1000', 'Object End Date': '-1000'}}

    def image(self, name, colour='red'):
        path = self.images / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (120, 80), colour).save(path)
        return path

    def write_manifest(self, rows):
        self.manifest.write_text(''.join(json.dumps(x) + '\n' for x in rows))

    def prepare(self, **kwargs):
        return met.prepare(self.root, self.images.parent, self.out, **kwargs)

    def review(self, **updates):
        row = json.loads((self.out / 'queue.json').read_text())[0]
        data = {k: row.get(k, '') for k in met.REVIEW_FIELDS}
        data.update(inscription_id='side-a', reviewer='Test reviewer', association_evidence='Synthetic association', rights_evidence='Synthetic rights', regions_json=json.dumps([{'bbox': [5, 5, 30, 40], 'gardiner': 'G17'}]), association_confirmed='YES', rights_confirmed='YES', regions_confirmed='YES')
        data.update(updates)
        path = self.out / 'review.csv'
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=met.REVIEW_FIELDS)
            writer.writeheader()
            writer.writerow(data)
        return path

    def commons(self, key, page, colour='red', **updates):
        path = self.images.parent / 'commons-met' / str(key) / f'{page}.jpg'
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (120, 80), colour).save(path)
        record = {'pageid': page, 'sha256': c.sha(path), 'license': 'CC0', 'pageUrl': f'https://commons.wikimedia.org/?curid={page}'}
        record.update(updates)
        path.with_suffix('.json').write_text(json.dumps(record))
        return path

    def test_commons_parent_not_page_id_and_catalogue_filter(self):
        self.commons(1, 2)
        self.commons(4, 3, 'blue')
        other = self.record(5, 'Writing armchair', '1976.50')
        other['metadata']['Department'] = 'The American Wing'
        with self.cat.open('a') as stream:
            stream.write(json.dumps(other) + '\n')
        self.commons(5, 6, 'green')
        report = self.prepare()
        self.assertEqual(report['image_status_counts'], {'CANDIDATE_ONLY': 1, 'NOT_SCREENED': 2})
        queue = json.loads((self.out / 'queue.json').read_text())
        self.assertEqual(queue[0]['object_id'], '1')
        self.assertEqual(queue[0]['evidence'][0]['commons_page_id'], '2')
        self.assertEqual(queue[0]['evidence'][0]['commons_metadata']['license'], 'CC0')
        export = self.base / 'observations'
        met.import_review(self.root, self.out, self.review(), export)
        records, _ = o.load_export(export)
        self.assertEqual(records[0]['museum_catalogue_evidence']['image_association_candidates'][0]['commons_page_id'], '2')

    def test_commons_invalid_sidecars_and_conflicting_manifest(self):
        self.commons(1, 501, pageid=502)
        missing = self.commons(2, 503)
        missing.with_suffix('.json').unlink()
        conflict = self.commons(3, 504)
        self.write_manifest([{'objectId': 1, 'localPath': str(conflict)}])
        report = self.prepare()
        self.assertEqual(report['image_status_counts'], {'INVALID_COMMONS_SIDECAR': 2, 'CONFLICT': 1})
        self.assertEqual(report['review_images'], 0)

    def test_commons_checksum_mismatch_excluded(self):
        self.commons(1, 501, sha256='0'*64)
        report = self.prepare()
        self.assertEqual(report['candidate_objects'], 1)
        self.assertEqual(report['review_images'], 0)
        self.assertIn('SHA-256 differs', (self.out / 'issues.csv').read_text())

    def test_commons_sidecar_change_rejects_import(self):
        path = self.commons(1, 501)
        self.prepare()
        review = self.review()
        sidecar = path.with_suffix('.json')
        sidecar.write_text(sidecar.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'sidecar changed'):
            met.import_review(self.root, self.out, review, self.base / 'bad')

    def test_commons_reserved_and_explicit_conflict(self):
        self.commons(1, 501, partition='test')
        self.commons(2, 502, objectId=3)
        report = self.prepare()
        self.assertEqual(report['image_status_counts'], {'RESERVED_EXCLUDED': 1, 'CONFLICT': 1})
        self.assertEqual(report['review_images'], 0)

    def test_exact_mapping_and_conservative_candidates(self):
        exact = self.image('arbitrary.png')
        self.image('met-2.png', 'blue')
        self.image('Something MET 12.1.3.png', 'green')
        self.image('prefix1suffix.png')
        self.image('4.png')
        self.write_manifest([{'objectId': 1, 'localImagePath': str(exact)}])
        report = self.prepare()
        self.assertEqual(report['candidate_objects'], 3)
        self.assertEqual(report['review_images'], 3)
        self.assertEqual(report['image_status_counts']['UNMATCHED'], 2)
        queue = json.loads((self.out / 'queue.json').read_text())
        self.assertEqual([x['object_id'] for x in queue], ['1', '2', '3'])
        self.assertEqual(queue[0]['image_sha256'], c.sha(exact))
        self.assertEqual(queue[0]['status'], 'CANDIDATE_ONLY')
        self.assertFalse(report['training_approved'])
        self.assertTrue((self.out / queue[0]['preview']).is_file())
        self.assertEqual(c.read_csv(self.out / 'museum_review_template.csv'), [])
        self.assertIn('Export reviewed CSV', (self.out / 'index.html').read_text())

    def test_conflicting_and_reserved_mappings_excluded(self):
        conflict = self.image('1.png')
        held = self.image('2.png')
        self.image('test/3.png')
        self.write_manifest([{'objectId': 2, 'localPath': str(conflict)}, {'objectId': 2, 'localPath': str(held), 'source_split': 'test'}])
        report = self.prepare()
        self.assertEqual(report['review_images'], 0)
        self.assertEqual(report['image_status_counts'], {'CONFLICT': 1, 'RESERVED_EXCLUDED': 1})

    def test_outside_path_and_invalid_url_not_matched(self):
        local = self.image('arbitrary.png')
        outside = self.base / 'outside.png'
        Image.new('RGB', (20, 20)).save(outside)
        self.write_manifest([{'objectId': 1, 'localPath': str(outside)}, {'objectUrl': 'https://evil.example/art/collection/search/2', 'localPath': str(local)}])
        self.assertEqual(self.prepare()['candidate_objects'], 0)

    def test_image_hash_conflict_and_bounded_batch(self):
        self.image('1.png')
        self.image('2.png')
        self.image('3.png', 'blue')
        report = self.prepare(limit=2)
        self.assertEqual(report['candidate_objects'], 3)
        self.assertEqual(report['review_images'], 0)
        self.assertEqual(report['review_issues'], 2)

    def test_review_import_is_provisional_and_fingerprinted(self):
        self.image('1.png')
        self.prepare()
        review = self.review()
        export = self.base / 'observations'
        report = met.import_review(self.root, self.out, review, export)
        self.assertEqual(report['signs'], 1)
        records, manifest = o.load_export(export)
        self.assertEqual(records[0]['artefact_id'], 'MET:1')
        self.assertEqual(records[0]['partition'], 'unassigned')
        self.assertEqual(records[0]['occurrences'][0]['bbox'], [5, 5, 30, 40])
        self.assertEqual(records[0]['metadata']['material']['status'], 'SOURCE_RECORDED')
        self.assertFalse(manifest['training_approved'])
        self.assertTrue((export / 'release_review.csv').exists())
        self.cat.write_text(self.cat.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            met.import_review(self.root, self.out, review, self.base / 'bad')

    def test_incomplete_or_modified_review_rejected(self):
        image = self.image('1.png')
        self.prepare()
        for updates, reason in [({'rights_confirmed': 'NO'}, 'Explicit'), ({'object_id': '2'}, 'differs'), ({'regions_json': '[{"bbox":[0,0,121,10]}]'}, 'Invalid')]:
            with self.subTest(updates=updates):
                with self.assertRaisesRegex(ValueError, reason):
                    met.import_review(self.root, self.out, self.review(**updates), self.base / 'bad')
        review = self.review()
        Image.new('RGB', (120, 80), 'blue').save(image)
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            met.import_review(self.root, self.out, review, self.base / 'bad')


if __name__ == '__main__':
    unittest.main()
