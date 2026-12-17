import csv
import gzip
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image
from pictoglyphml.datasets import release_preparation as release
from pictoglyphml.datasets.cohort_audit import digest


class ReleasePreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.modern = self.root / 'modern'
        self.recovered = self.root / 'recovered'
        self.modern.mkdir()
        self.recovered.mkdir()
        self.archive = self.root / 'source' / release.ARCHIVE
        self.archive.parent.mkdir(parents=True)
        self.rows = []
        with ZipFile(self.archive, 'w') as source:
            for i, partition in enumerate(('train', 'validation', 'test')):
                data = io.BytesIO()
                Image.new('L', (32, 32), i).save(data, format='PNG')
                original = 'test' if partition == 'test' else 'train'
                member = f'DevanagariHandwrittenCharacterDataset/{original.title()}/digit_{i}/{i}.png'
                source.writestr(member, data.getvalue())
                self.rows.append(dict(collection=release.COLLECTION, archive=release.ARCHIVE, member=member, image_sha256=hashlib.sha256(data.getvalue()).hexdigest(), source_label=f'digit_{i}', source_partition=original, proposed_partition=partition, review_flags='', training_approved='false'))
        self.sha = digest(self.archive)
        self.patcher = patch.object(release, 'PUBLISHER_SHA256', self.sha)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.write_reports()

    def write_reports(self, forbidden=None):
        manifest = self.modern / 'candidate-manifest.csv.gz'
        with gzip.open(manifest, 'wt', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=self.rows[0])
            writer.writeheader()
            writer.writerows(self.rows)
        modern_path = self.modern / 'summary.json'
        rights = dict(collection=release.COLLECTION, path=release.ARCHIVE, sha256=self.sha, published_sha256=self.sha, decision='APPROVED_LOCAL', licence='CC BY 4.0', source_url='https://example.org', attribution='Fixture', approved_by='test')
        modern_path.write_text(json.dumps(dict(status='MODERN_CANDIDATES_REVIEW_REQUIRED', training_approved=False, collection=release.COLLECTION, archive_sha256=self.sha, source_rights=rights, candidate_manifest_sha256=digest(manifest), evidence_sha256={}, proposed_partitions=dict(train=1, validation=1, test=1), source_images=3, source_classes=3)))
        hashes = self.recovered / 'reserved-hashes.csv.gz'
        with gzip.open(hashes, 'wt', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['collection', 'path', 'member', 'sha256', 'status', 'error'])
            writer.writerow(['fixture', 'test.png', '', forbidden or 'a'*64, 'HASHED', ''])
        (self.recovered / 'summary.json').write_text(json.dumps(dict(status='RESERVED_HASH_AUDIT_COMPLETE', training_approved=False, counts=dict(unresolved=0, hashed_occurrences=1, reserved_occurrences=1), distinct_reserved_hashes=1, modern_train_validation_overlap_hashes=0, reserved_hashes_sha256=digest(hashes), input_sha256={str(manifest): digest(manifest), str(modern_path): digest(modern_path)})))

    def execute(self):
        return release.run(self.root / 'source', self.modern, self.recovered, self.root / 'output')

    def test_materialises_unapproved_original_bytes(self):
        report = self.execute()
        self.assertFalse(report['training_approved'])
        output = self.root / 'output'
        with (output / 'candidate-release.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row['training_approved'], 'false')
            self.assertEqual(digest(output / row['image_path']), row['sha256'])
        with self.assertRaises(ValueError):
            self.execute()

    def test_reserved_learning_overlap_rejected(self):
        self.write_reports(self.rows[0]['image_sha256'])
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse((self.root / 'output').exists())

    def test_changed_manifest_rejected(self):
        with (self.modern / 'candidate-manifest.csv.gz').open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaises(ValueError):
            self.execute()

    def test_test_partition_promotion_rejected(self):
        self.rows[-1]['proposed_partition'] = 'train'
        self.write_reports()
        with self.assertRaises(ValueError):
            self.execute()


if __name__ == '__main__':
    unittest.main()
