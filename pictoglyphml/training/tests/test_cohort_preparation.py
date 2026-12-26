import csv
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from pictoglyphml.datasets.cohort_audit import stamp
from pictoglyphml.datasets.cohort_resolution import ARCHIVE, EXTRACTED, COLLECTION, INVENTORY_COLLECTION, resolve_aliases, run as resolve
from pictoglyphml.datasets.reserved_audit import ReservedReader, run as audit_reserved


def write_csv(path, rows):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class PreparationTests(unittest.TestCase):
    def test_exact_alias_only(self):
        original = dict(path=ARCHIVE, member='sign_crops/a/sign.jpg', status='hashed_image', collection=INVENTORY_COLLECTION, annotation_collection=COLLECTION, sha256='a'*64)
        copy = dict(original, path=EXTRACTED + original['member'], member='', annotation_collection='')
        self.assertEqual(resolve_aliases([original, copy]), (1, 1))
        self.assertEqual(resolve_aliases([original, dict(copy, sha256='b'*64)]), (0, 1))
        self.assertEqual(resolve_aliases([original, dict(copy, path=copy['path'] + '2')]), (0, 1))

    def test_conflict_and_quarantine_retained(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audit = root / 'audit'
            audit.mkdir()
            sha = 'a'*64
            member = 'sign_crops/a/VAT00705_T_front_x_ColorA.jpg'
            row = dict(sha256=sha, collection=INVENTORY_COLLECTION, path=ARCHIVE, member=member, status='hashed_image', annotation_collection=COLLECTION, identity_candidate='a', group_candidate='VAT00705_T', annotation_status='PREFERRED_LABEL_MATCH_PENDING_REVIEW')
            copy = dict(row, path=EXTRACTED + member, member='', annotation_collection='', identity_candidate='', group_candidate='', annotation_status='')
            write_csv(audit / 'image-aliases.csv.gz', [row, copy])
            write_csv(audit / 'candidate-review.csv.gz', [dict(sha256=sha, collection=COLLECTION, archive=ARCHIVE, member=member, identity_candidate='a', group_candidate='VAT00705_T', annotation_status=row['annotation_status'], audit_occurrences=2, review_flags='UNRESOLVED_ALIAS_ANNOTATION|EXACT_BYTE_ALIAS|LABEL_CONFLICT_CANDIDATE', training_approved='false')])
            (audit / 'summary.json').write_text(json.dumps(dict(status='COHORT_AUDIT_COMPLETE_REVIEW_REQUIRED', training_approved=False, queue_records=1, queue_protocol_sha256='b'*64, collections={COLLECTION:{'joined_images':1}})))
            result = resolve(audit, root / 'out')
            self.assertEqual(result['counts']['storage_alias_review_resolved'], 1)
            self.assertEqual(result['counts']['REVIEW_REQUIRED'], 1)
            with gzip.open(root / 'out/candidate-resolution.csv.gz', 'rt') as stream:
                row = next(csv.DictReader(stream))
            self.assertIn('LABEL_CONFLICT_CANDIDATE', row['remaining_flags'])
            self.assertIn('QUARANTINED_TABLET', row['remaining_flags'])
            self.assertNotIn('UNRESOLVED_ALIAS_ANNOTATION', row['remaining_flags'])

    def test_reserved_file_zip_and_overlap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / 'data'
            data.mkdir()
            (data / 'test.png').write_bytes(b'abc')
            with ZipFile(data / 'test.zip', 'w') as archive:
                archive.writestr('Test/img.png', b'def')
            sha = hashlib.sha256(b'abc').hexdigest()
            inventory = root / 'inventory.csv'
            rows = [dict(collection='source', path='test.png', member='', status='reserved_image', bytes=3, sha256=''), dict(collection='source', path='test.zip', member='Test/img.png', status='reserved_image', bytes=3, sha256='')]
            write_csv(inventory, rows)
            audit = root / 'audit'
            audit.mkdir()
            write_csv(audit / 'candidate-review.csv.gz', [{'sha256':sha}])
            (audit / 'summary.json').write_text(json.dumps(dict(status='COHORT_AUDIT_COMPLETE_REVIEW_REQUIRED', training_approved=False, inventory=str(inventory), inventory_stat=list(stamp(inventory)), rows_scanned=2, reserved_occurrences_without_sha256=2, queue_records=1)))
            result = audit_reserved(data, inventory, audit, root / 'out')
            self.assertEqual(result['status'], 'RESERVED_HASH_AUDIT_COMPLETE')
            self.assertEqual(result['distinct_candidate_overlap_hashes'], 1)
            self.assertEqual(result['distinct_reserved_hashes'], 2)
            (data / 'test.png').unlink()
            self.assertEqual(audit_reserved(data, inventory, audit, root / 'out2')['status'], 'RESERVED_HASH_AUDIT_INCOMPLETE')

    def test_reserved_unsafe_path_and_size(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'x.png').write_bytes(b'abc')
            reader = ReservedReader(root)
            for row in [dict(path='../x.png', member='', bytes=3, sha256=''), dict(path='x.png', member='', bytes=4, sha256='')]:
                with self.assertRaises(ValueError):
                    reader.read(row)
            reader.close()
