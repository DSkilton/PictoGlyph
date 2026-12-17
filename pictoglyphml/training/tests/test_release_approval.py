import csv
import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.datasets import release_approval as approval
from pictoglyphml.training.queue.validator import validate_manifest, REVIEW_CHECKS


class ReleaseApprovalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.release, self.review, self.recovered, self.output = [self.root / p for p in ('draft', 'review', 'recovered', 'approved')]
        for directory in (self.release, self.review, self.recovered):
            directory.mkdir()
        self.manifest = self.release / 'candidate-release.csv'
        self.rows, self.labels = [], []
        for label, glyph in approval.MAPPING.items():
            self.labels.append(dict(source_label=label, candidate_glyph=glyph, candidate_codepoints=approval.codepoints(glyph), train=1, validation=1, test=1, evidence='Publisher evidence'))
            for i, part in enumerate(('train', 'validation', 'test')):
                content = f'{label}:{part}'.encode()
                sha = hashlib.sha256(content).hexdigest()
                relative = f'images/{sha[:2]}/{sha}.png'
                target = self.release / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                raw = label.split(':')[1]
                source_part = 'test' if part == 'test' else 'train'
                member = f'DevanagariHandwrittenCharacterDataset/{source_part.title()}/{raw}/{i}.png'
                self.rows.append(dict(id=f'{approval.COLLECTION}:{sha}', image_path=relative, sha256=sha, label=label, group=f'sha256:{sha}', partition=part, material='unknown', representation='handwritten_character', training_approved='false', source_collection=approval.COLLECTION, source_archive=approval.ARCHIVE, source_member=member, source_label=raw, source_partition=source_part, width=32, height=32, group_basis='EXACT_IMAGE_HASH_PROXY_NOT_WRITER', identity_status='PENDING', licence='CC BY 4.0', source_url='https://doi.org/10.24432/C5XS53', attribution='Dataset authors'))
        self.write_csv(self.manifest, self.rows)
        self.write_csv(self.review / 'label-candidates.csv', self.labels)
        (self.review / 'label-review.html').write_text('review')
        (self.release / 'label-review.csv').write_text('original labels')
        self.hashes = self.recovered / 'reserved-hashes.csv.gz'
        with gzip.open(self.hashes, 'wt') as f:
            f.write('status,sha256\nHASHED,' + 'a' * 64 + '\n')
        self.recovery_report = self.recovered / 'summary.json'
        self.recovery_report.write_text(json.dumps(dict(status='RESERVED_HASH_AUDIT_COMPLETE', training_approved=False, counts=dict(unresolved=0, hashed_occurrences=1, reserved_occurrences=1), distinct_reserved_hashes=1, modern_train_validation_overlap_hashes=0, reserved_hashes_sha256=approval.digest(self.hashes))))
        counts = dict.fromkeys(('train', 'validation', 'test'), 46)
        (self.release / 'summary.json').write_text(json.dumps(dict(status='RELEASE_DRAFT_REVIEW_REQUIRED', training_approved=False, manifest_sha256=approval.digest(self.manifest), label_review_sha256=approval.digest(self.release / 'label-review.csv'), archive_sha256=approval.PUBLISHER_SHA256, counts=counts, input_sha256={str(self.hashes): approval.digest(self.hashes), str(self.recovery_report): approval.digest(self.recovery_report)})))
        patcher = patch.multiple(approval, DRAFT_SHA256=approval.digest(self.manifest), DRAFT_LABEL_SHA256=approval.digest(self.release / 'label-review.csv'), REVIEW_CSV_SHA256=approval.digest(self.review / 'label-candidates.csv'), REVIEW_HTML_SHA256=approval.digest(self.review / 'label-review.html'), RECOVERY_REPORT_SHA256=approval.digest(self.recovery_report), RECOVERY_HASHES_SHA256=approval.digest(self.hashes), EXPECTED_COUNTS=counts)
        patcher.start(); self.addCleanup(patcher.stop)

    def write_csv(self, path, rows):
        with path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

    def test_freeze_and_queue_validation(self):
        before = approval.digest(self.manifest)
        evidence = approval.run(self.release, self.review, self.recovered, self.output, 'DS')
        self.assertTrue(evidence['training_approved'])
        self.assertEqual(set(evidence['checks']), REVIEW_CHECKS)
        self.assertEqual(validate_manifest(self.output / 'manifest.csv', self.release), approval.EXPECTED_COUNTS)
        self.assertEqual(approval.digest(self.manifest), before)
        self.assertEqual(evidence['manifest_sha256'], approval.digest(self.output / 'manifest.csv'))
        with self.assertRaises(ValueError):
            approval.run(self.release, self.review, self.recovered, self.output, 'DS')

    def test_changed_review_rejected(self):
        (self.review / 'label-review.html').write_text('changed')
        with self.assertRaises(ValueError):
            approval.run(self.release, self.review, self.recovered, self.output, 'DS')
        self.assertFalse(self.output.exists())

    def test_test_promotion_rejected(self):
        self.rows[2]['partition'] = 'train'
        self.write_csv(self.manifest, self.rows)
        with self.assertRaises(ValueError):
            approval.approved_rows(self.manifest, approval.checked_review(self.review / 'label-candidates.csv'), set())

    def test_reserved_hash_rejected(self):
        with self.assertRaises(ValueError):
            approval.approved_rows(self.manifest, approval.checked_review(self.review / 'label-candidates.csv'), {self.rows[0]['sha256']})


if __name__ == '__main__':
    unittest.main()
