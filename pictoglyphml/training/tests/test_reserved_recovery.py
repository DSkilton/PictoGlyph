import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from pictoglyphml.training.reserved_recovery import recover_tar


class RecoveryTests(unittest.TestCase):
    def create(self, path, members):
        with tarfile.open(path, 'w:gz') as archive:
            for name, data in members:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))

    def test_exact_member_and_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.tar.gz'
            self.create(path, [('test/a.png', b'abc'), ('train/b.png', b'def')])
            result = recover_tar(path, {'test/a.png': (3, ''), 'test/missing.png': (3, '')})
            self.assertEqual(result['test/a.png'], (hashlib.sha256(b'abc').hexdigest(), ''))
            self.assertEqual(result['test/missing.png'][0], '')
            self.assertEqual(len(result), 2)

    def test_duplicate_and_wrong_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.tar.gz'
            self.create(path, [('a', b'x'), ('a', b'x'), ('b', b'xyz')])
            result = recover_tar(path, {'a': (1, ''), 'b': (2, '')})
            self.assertTrue(all(not sha for sha, _ in result.values()))

    def test_wrong_checksum_and_unsafe_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.tar.gz'
            self.create(path, [('a', b'x')])
            self.assertFalse(recover_tar(path, {'a': (1, '0' * 64)})['a'][0])
            with self.assertRaises(ValueError):
                recover_tar(path, {'../a': (1, '')})

    def test_merge_and_overlap(self):
        import csv
        import gzip
        import json
        from pictoglyphml.training.cohort_audit import digest, stamp
        from pictoglyphml.training.reserved_recovery import run
        from pictoglyphml.training.modern_cohort import reserved_evidence

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audit, previous, modern, output = (root / name for name in ('audit', 'previous', 'modern', 'output'))
            for path in (audit, previous, modern):
                path.mkdir()
            self.create(root / 'source.tar.gz', [('test/a.png', b'abc')])
            sha = hashlib.sha256(b'abc').hexdigest()
            old_sha = hashlib.sha256(b'def').hexdigest()
            def write_csv(path, fields, rows):
                opener = gzip.open if path.suffix == '.gz' else open
                with opener(path, 'wt', encoding='utf-8', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(fields)
                    writer.writerows(rows)
            def write_json(path, data):
                path.write_text(json.dumps(data), encoding='utf-8')
            inventory = root / 'inventory.csv'
            write_csv(inventory, ['collection', 'path', 'member', 'status', 'bytes', 'sha256'], [('c', 'source.tar.gz', 'test/a.png', 'reserved_image', 3, ''), ('d', 'b.png', '', 'reserved_image', 3, '')])
            write_json(audit / 'summary.json', {'inventory_stat': list(stamp(inventory)), 'inventory': str(inventory), 'rows_scanned': 2, 'queue_records': 1})
            write_csv(audit / 'candidate-review.csv.gz', ['sha256'], [(old_sha,)])
            write_json(previous / 'summary.json', {'status': 'RESERVED_HASH_AUDIT_INCOMPLETE', 'training_approved': False, 'counts': {'reserved_occurrences': 2, 'hashed_occurrences': 1, 'unresolved': 1}, 'distinct_reserved_hashes': 1})
            write_csv(previous / 'reserved-hashes.csv.gz', ['collection', 'path', 'member', 'sha256', 'status', 'error'], [('c', 'source.tar.gz', 'test/a.png', '', 'UNRESOLVED', 'Unsupported reserved container'), ('d', 'b.png', '', old_sha, 'HASHED', '')])
            manifest = modern / 'candidate-manifest.csv.gz'
            write_csv(manifest, ['image_sha256', 'proposed_partition'], [(sha, 'train')])
            write_json(modern / 'summary.json', {'candidate_manifest_sha256': digest(manifest), 'source_images': 1, 'evidence_sha256': {str(p): digest(p) for p in (audit / 'summary.json', previous / 'summary.json', previous / 'reserved-hashes.csv.gz')}})
            result = run(root, inventory, audit, previous, modern, output)
            self.assertEqual(result['counts']['unresolved'], 0)
            self.assertEqual(result['recovered_occurrences'], 1)
            self.assertEqual(result['modern_train_validation_overlap_hashes'], 1)
            self.assertEqual(result['distinct_candidate_overlap_hashes'], 1)
            self.assertEqual(reserved_evidence(output)[1], {sha, old_sha})
