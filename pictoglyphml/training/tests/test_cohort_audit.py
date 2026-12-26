import csv
import gzip
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from pictoglyphml.datasets.cohort_audit import COLLECTIONS, EXPECTED_STATUSES, Annotation, Candidate, canonical, run


class CohortAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.join = self.root / 'join'
        self.join.mkdir()
        self.queue = self.root / 'queue.sqlite3'
        self.inventory = self.root / 'inventory.csv'
        self.output = self.root / 'output'
        self.sha = 'a' * 64
        self.archive = 'scripts/old-babylonian-signs/sign_crops.zip'
        self.member = 'sign_crops/a/HS_1_front_123456789abc_ColorA.jpg'
        self.fingerprints = {'mmm': 'b' * 64}
        self.protocol = {'fingerprints': self.fingerprints}
        self.protocol_hash = hashlib.sha256(canonical(self.protocol).encode()).hexdigest()
        self.fields = ['collection', 'archive', 'member', 'identity_candidate', 'group_family_candidate', 'group_candidate', 'status', 'occurrence_candidate', 'representation', 'training_approved', 'embedding_join_status', 'image_sha256', 'embedding_protocol_sha256', 'rights_status']

    def fixture(self, aliases=(), extras=(), missing=False):
        with sqlite3.connect(self.queue) as db:
            db.execute('CREATE TABLE config (id INTEGER PRIMARY KEY, value TEXT)')
            db.execute('CREATE TABLE records (sha TEXT PRIMARY KEY, metadata TEXT)')
            db.execute('INSERT INTO config VALUES (1,?)', (canonical(self.protocol),))
            metadata = {'path': self.archive, 'archive_member_or_row': self.member, 'collection': COLLECTIONS[0], 'image_sha256': self.sha, 'training_approved': False, 'rights_status': 'LOCAL_INFERENCE_ONLY'}
            db.execute('INSERT INTO records VALUES (?,?)', (self.sha, json.dumps(metadata)))
        summary = {'status': 'EXPLORATORY_JOIN_COMPLETE', 'training_approved': False, 'unmatched_queue_records': 0, 'queue_protocol_sha256': self.protocol_hash, 'queue_records': 1, 'collections': {}}
        row = {'collection': COLLECTIONS[0], 'archive': self.archive, 'member': self.member, 'identity_candidate': '𒀀', 'group_candidate': 'HS_1', 'status': EXPECTED_STATUSES[COLLECTIONS[0]], 'training_approved': 'false', 'embedding_join_status': 'MATCHED_EXPLORATORY_ONLY', 'image_sha256': self.sha, 'embedding_protocol_sha256': self.protocol_hash, 'rights_status': 'LOCAL_INFERENCE_ONLY'}
        for collection in COLLECTIONS:
            rows = [row] if collection == COLLECTIONS[0] else []
            rows.extend({**row, **extra, 'embedding_join_status': 'NO_EXACT_MEMBER_MATCH', 'image_sha256': '', 'embedding_protocol_sha256': '', 'rights_status': ''} for extra in extras if extra.get('collection', COLLECTIONS[0]) == collection)
            with gzip.open(self.join / f'{collection}-embedding-join.csv.gz', 'wt', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, self.fields)
                writer.writeheader()
                writer.writerows(rows)
            summary['collections'][collection] = {'annotation_rows': len(rows), 'matched_embeddings': int(collection == COLLECTIONS[0])}
        (self.join / 'summary.json').write_text(json.dumps(summary))
        with self.inventory.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['collection', 'path', 'member', 'status', 'sha256'])
            if not missing:
                writer.writerow(['scripts/old-babylonian-signs', self.archive, self.member, 'hashed_image', self.sha])
            writer.writerows(aliases)

    def execute(self, forbidden=(), fingerprints=None):
        return run(self.join, self.inventory, self.queue, self.output, set(forbidden), self.fingerprints if fingerprints is None else fingerprints)['collections'][COLLECTIONS[0]]

    def test_clean_still_unapproved(self):
        self.fixture()
        result = self.execute()
        self.assertEqual(result['no_detected_flags'], 1)
        with gzip.open(self.output / 'candidate-review.csv.gz', 'rt') as stream:
            self.assertEqual(next(csv.DictReader(stream))['training_approved'], 'false')

    def test_conflicting_alias(self):
        member = 'sign_crops/b/HS_2_front_123456789abc_ColorA.jpg'
        self.fixture(aliases=[['scripts/old-babylonian-signs', self.archive, member, 'hashed_image', self.sha]], extras=[{'member': member, 'identity_candidate': '𒀭', 'group_candidate': 'HS_2'}])
        result = self.execute()
        self.assertEqual(result['LABEL_CONFLICT_CANDIDATE'], 1)
        self.assertEqual(result['GROUP_CONFLICT_CANDIDATE'], 1)
        self.assertEqual(result['MULTIPLE_AUDIT_OCCURRENCES'], 1)

    def test_reserved_and_unresolved_alias(self):
        self.fixture(aliases=[['scripts/other', 'scripts/other/test.zip', 'a.jpg', 'reserved_image', self.sha]])
        result = self.execute([self.sha])
        for flag in ('RESERVED_OR_NONSTANDARD_AUDIT_ALIAS', 'EXPLICIT_BENCHMARK_OR_REVIEW_EXCLUSION', 'UNRESOLVED_ALIAS_ANNOTATION', 'CROSS_INVENTORY_COLLECTION_ALIAS'):
            self.assertEqual(result[flag], 1)

    def test_missing_inventory_match(self):
        self.fixture(missing=True)
        self.assertEqual(self.execute()['MISSING_OR_DUPLICATE_EXACT_AUDIT_MEMBER'], 1)

    def test_changed_exclusions_fail(self):
        self.fixture()
        with self.assertRaisesRegex(ValueError, 'fingerprints differ'):
            self.execute(fingerprints={})
        self.assertFalse(self.output.exists())

    def test_changed_queue_metadata_fails(self):
        self.fixture()
        with sqlite3.connect(self.queue) as db:
            db.execute('UPDATE records SET metadata=?', (json.dumps({'path': 'wrong', 'archive_member_or_row': self.member, 'collection': COLLECTIONS[0], 'image_sha256': self.sha}),))
        with self.assertRaisesRegex(ValueError, 'metadata differs'):
            self.execute()


if __name__ == '__main__':
    unittest.main()
