import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from pictoglyphml.experiments.pg_extended_research.common import csv_write, json_write, read_csv, sha
from pictoglyphml.experiments.pg_spatial_research.catmus_review import CARD
from pictoglyphml.experiments.pg_spatial_research.reports.catmus import prepare, review_html


class CatmusReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.staged = self.root / 'catmus-staged-v2'
        self.review = self.root / 'catmus-review-v2'
        self.download = self.root / 'catmus-source/download.json'
        prior = self.root / 'catmus-review/audit.json'
        for folder in (self.staged, self.download.parent, prior.parent):
            folder.mkdir()
        source = dict(kind='catmus', repository='CATMuS/medieval', revision=CARD.rsplit('/', 1)[1],
                      publisher_test_used=False, files=[{'path': 'train/fixture.parquet'}])
        json_write(self.download, source)
        rows = []
        for i, split in enumerate(('train', 'validation')):
            path = self.staged / f'{i}.png'
            image = Image.new('L', (80, 24), 255)
            image.putpixel((20 + i, 10), 0)
            image.save(path)
            rows.append(dict(id=f'line{i}', sha256=sha(path), group=f'group{i}', image_path=path.name, partition=split,
                             original_partition='train', publisher_gen_split='train', source_reference='fixture',
                             layout_region='main', training_approved='false', text='PRIVATE', date_review='CONFLICT_PENDING' if i else ''))
        manifest = self.staged / 'manifest-staged.csv'
        csv_write(manifest, rows, list(rows[0]))
        json_write(self.staged / 'staging.json', dict(source=source, manifest_sha256=sha(manifest),
                   download_record_sha256=sha(self.download), counts={'train': 1, 'validation': 1}, groups={'train': 1, 'validation': 1}))
        self.inventory = self.root / 'inventory.csv'
        csv_write(self.inventory, rows[:1], ['sha256'])
        protected = self.root / 'protected.csv'
        protected.write_text('id,group,sha256\n')
        sequences = self.root / 'sequences.jsonl'
        sequences.write_text('{}\n')
        json_write(prior, dict(protected=[[str(protected), sha(protected)]], protected_jsonl=[[str(sequences), sha(sequences)]],
                               inventory=str(self.inventory), inventory_sha256=sha(self.inventory), reserved_test_evaluated=False))

    def test_report_preserves_human_edits_and_rechecks_pins(self):
        report = prepare(self.root)
        self.assertEqual(report['exact_overlap_matches'], 1)
        self.assertEqual(report['pending_date_groups'], ['group1'])
        self.assertEqual(report['rights_decisions'], {'PENDING': 2})
        ranked = Path(report['visual_candidates'])
        self.assertEqual(read_csv(ranked)[0]['validation_id'], 'line1')
        self.assertNotIn('PRIVATE', ranked.read_text())
        review = self.review / 'rights-review.csv'
        edit = review.read_text().replace('PENDING', 'DECLINED', 1)
        review.write_text(edit)
        self.assertEqual(prepare(self.root)['rights_decisions'], {'DECLINED': 1, 'PENDING': 1})
        self.assertEqual(review.read_text(), edit)
        self.inventory.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            prepare(self.root)

    def test_rejects_changed_source(self):
        self.download.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            prepare(self.root)
        self.assertFalse(self.review.exists())

    def test_rejects_changed_review_pin(self):
        prepare(self.root)
        path = self.review / 'audit.json'
        audit = json.loads(path.read_text())
        audit['protected'] = []
        json_write(path, audit)
        with self.assertRaisesRegex(ValueError, 'pinned inputs'):
            prepare(self.root)

    def test_review_html_escapes_decisions_and_uses_only_staged_images(self):
        report = prepare(self.root)
        path = self.review / 'rights-review.csv'
        rows = read_csv(path)
        rows[0].update(shelfmark='A & B <script>', item_rights_evidence='javascript:alert(1)',
                       institution_policy='https://example.org/path?a=1&b=2')
        path.unlink()
        csv_write(path, rows, list(rows[0]))
        before = sha(path)
        html = review_html(self.root, report)
        self.assertIn('A &amp; B &lt;script&gt;', html)
        self.assertIn('Conflict pending', html)
        self.assertIn('href="https://example.org/path?a=1&amp;b=2"', html)
        self.assertNotIn('javascript:', html)
        self.assertNotIn('PRIVATE', html)
        self.assertEqual(html.count('src="data:image/png;base64,'), 2)
        self.assertEqual(sha(path), before)
        (self.staged / '1.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            review_html(self.root, report)
