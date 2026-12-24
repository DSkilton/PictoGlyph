import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.experiments.pg_contextual_research import lire


def write(path, text):
    data = text.encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def row(i, group, part, text, province, start):
    return {
        'id': f'lire:{i}', 'group': f'lire:component:{group}', 'partition': part, 'signs': list(text),
        'source': lire.SOURCE, 'reading_order_verified': True,
        'candidate_evidence': {'source_aliases': {'EDH-ID': str(i)}},
        'context': {'language': 'Latin', 'date_start': start, 'date_end': 50, 'region': province, 'material': 'stone'}
    }


class LireTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / 'sequences.jsonl'
        self.rows = [
            row(1, 10, 'train', 'AVE', 'Roma', -20),
            row(2, 10, 'train', 'AVETE', 'Campania', 1),
            row(3, 11, 'validation', 'VALE', 'Roma', -20),
            {'id': 'lire:4', 'group': 'lire:component:12', 'partition': 'test'}
        ]
        self.review = dict(training_approved=True, reviewer='fixture', checks=dict.fromkeys(lire.CHECKS, True),
                           evidence=dict.fromkeys(lire.CHECKS, 'unit test'), approve_all_remaining_rows=True)

    def prepare(self):
        sha = write(self.path, ''.join(json.dumps(row) + '\n' for row in self.rows))
        review_sha = write(self.root / 'review.json', json.dumps(self.review))
        approval = dict(sha256=sha, training_approved=True, reviewer='fixture', review_sha256=review_sha, checks=dict.fromkeys(lire.CHECKS, True))
        approval_sha = write(self.root / 'approval.json', json.dumps(approval))
        pins = patch.multiple(lire, RELEASE_SHA=sha, APPROVAL_SHA=approval_sha)
        pins.start()
        self.addCleanup(pins.stop)

    def test_boundaries_metadata_and_reserved(self):
        self.prepare()
        a, b = lire.load(self.path)
        self.assertEqual(a['sequences'], [list('AVE'), list('AVETE')])
        self.assertEqual(a['sequence_ids'], ['lire:1', 'lire:2'])
        self.assertEqual((a['region'], a['date_min'], a['date_max']), ('', None, None))
        self.assertEqual((b['region'], b['date_min'], b['date_max']), ('Roma', -20, 50))
        self.assertEqual((a['split'], b['split']), ('train', 'validation'))

    def test_component_overlap(self):
        self.rows[-1]['group'] = self.rows[0]['group']
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'component crosses'):
            lire.load(self.path)

    def test_alias_overlap(self):
        self.rows[2]['candidate_evidence'] = self.rows[0]['candidate_evidence']
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'alias leaks'):
            lire.load(self.path)

    def test_unverified_order(self):
        self.rows[0]['reading_order_verified'] = False
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'order'):
            lire.load(self.path)

    def test_missing_evidence(self):
        self.review['evidence']['rights'] = ''
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'rights'):
            lire.load(self.path)

    def test_changed_files(self):
        self.prepare()
        for name in ('approval.json', 'review.json', 'sequences.jsonl'):
            path = self.root / name
            data = path.read_bytes()
            path.write_bytes(data + b' ')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                lire.load(self.path)
            path.write_bytes(data)
