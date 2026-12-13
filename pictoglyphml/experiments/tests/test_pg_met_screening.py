import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pictoglyphml.experiments import pg_met_review as met, pg_met_screening as s, pg_research_common as c


class FakeEncoder:
    def __init__(self):
        self.profile = {'model': 'synthetic', 'revision': 'test'}
        self.calls = 0

    def __call__(self, images):
        self.calls += len(images)
        return np.array([[im.getpixel((0, 0))[0] / 255] * 4 + [0.1] * 4 for im in images])


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / 'data'
        self.previous = self.base / 'previous'
        self.previous.mkdir()
        self.cat = self.root / s.CATALOGUE
        self.cat.parent.mkdir(parents=True)
        self.screened = self.root / met.CATALOGUE
        self.screened.parent.mkdir()
        self.screened.write_text('{}\n')
        self.cache = self.base / 'scores.sqlite'
        self.encoder = FakeEncoder()
        self.rows, self.catrows = [], []
        self.add(1, 101, 'Egyptian Art', 220)
        self.add(2, 102, 'Islamic Art', 20)
        self.add(3, 103, 'Ancient West Asian Art', 180)
        self.add(4, 104, 'Greek and Roman Art', 40)
        self.add(3, 105, 'Ancient West Asian Art', 190)
        self.finish()

    def add(self, key, page, department, red, status='NOT_SCREENED'):
        path = self.root / 'met-pilot/images/commons-met' / str(key) / f'{page}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (64, 48), (red, 20, 0)).save(path)
        path.with_suffix('.json').write_text(json.dumps({'pageid': page, 'sha256': c.sha(path), 'license': 'CC0'}))
        evidence, _ = met.commons_links(path, self.root)
        self.rows.append({'local_image_path': str(path.relative_to(self.root)), 'status': status, 'object_ids': str(key), 'evidence': json.dumps(evidence)})
        if not any(r['Object ID'] == str(key) for r in self.catrows):
            self.catrows.append({'Object ID': str(key), 'Department': department, 'Title': 'Inscribed tablet' if key % 2 else 'Vase', 'Is Public Domain': 'True' if key % 2 else 'False', 'Object Date': '100 BCE', 'Medium': 'clay'})
        return path

    def finish(self):
        s.write_csv(self.cat, list(self.catrows[0]), self.catrows)
        s.write_csv(self.previous / 'image_inventory.csv', list(self.rows[0]), self.rows)
        c.write_json(self.previous / 'summary.json', {'dataset_root': str(self.root), 'catalogue_sha256': c.sha(self.screened), 'local_images': len(self.rows)})

    def run_screen(self, name='run', **kwargs):
        return s.screen(self.root, self.previous, self.base / name, self.cache, self.encoder, **kwargs)

    def test_full_catalogue_and_one_per_object(self):
        result = self.run_screen(limit=100, batch_size=2)
        self.assertEqual((result['indexed_images'], result['indexed_objects'], result['sample_scored']), (5, 4, 4))
        self.assertEqual(result['catalogue_public_domain_objects'], 2)
        self.assertFalse(result['training_approved'])
        queue = json.loads((self.base / 'run/queue.json').read_text())
        self.assertEqual(len({r['object_id'] for r in queue}), 4)
        self.assertTrue((self.base / 'run/index.html').is_file())
        self.assertEqual(self.encoder.calls, 4)
        other = self.run_screen('second', limit=100, batch_size=2)
        self.assertEqual(other['cache_hits'], 4)
        self.assertEqual(self.encoder.calls, 4)

    def test_sample_deterministic_and_egyptian_priority(self):
        index, _, _ = s.load_index(self.root, self.previous)
        a = s.select_sample(index, 2, 2026)
        self.assertEqual(a, s.select_sample(index, 2, 2026))
        self.assertIn('1', {r['object_id'] for r in a})

    def test_excludes_reserved_and_changed_bytes(self):
        self.add(5, 106, 'Islamic Art', 50, status='RESERVED_EXCLUDED')
        self.finish()
        path = self.root / self.rows[0]['local_image_path']
        Image.new('RGB', (64, 48), 'green').save(path)
        result = self.run_screen()
        self.assertEqual(result['excluded_inventory_rows'], 1)
        self.assertEqual(result['sample_scored'], 3)
        self.assertEqual(result['issues'], 1)

    def test_cross_object_duplicates(self):
        self.add(5, 106, 'Islamic Art', 220)
        self.finish()
        result = self.run_screen()
        self.assertEqual(result['sample_scored'], 3)
        self.assertEqual(result['issues'], 2)

    def test_review_evaluation_and_invalid_identity(self):
        self.run_screen()
        batch = self.base / 'run'
        queue = json.loads((batch / 'queue.json').read_text())
        rows = [{**r, 'reviewer': 'Test', 'decision': 'WRITING_VISIBLE' if r['writing_cosine'] > .5 else 'NO_WRITING_VISIBLE', 'notes': ''} for r in queue]
        review = self.base / 'review.csv'
        s.write_csv(review, s.REVIEW_FIELDS, rows)
        result = s.evaluate(batch, review, self.base / 'eval')
        self.assertEqual(result['roc_auc_on_definite_reviews'], 1.)
        rows[0]['image_sha256'] = 'changed'
        s.write_csv(review, s.REVIEW_FIELDS, rows)
        with self.assertRaises(ValueError):
            s.evaluate(batch, review, self.base / 'invalid')

    def test_repair_viewer_preserves_queue_and_rebuilds_missing_previews(self):
        self.run_screen()
        batch = self.base / 'run'
        before = {name: c.sha(batch / name) for name in ('queue.json', 'summary.json', 'screening_scores.csv', 'index.html')}
        for path in (batch / 'previews').iterdir():
            path.unlink()
        result = s.repair_viewer(batch)
        self.assertEqual(result['images'], 4)
        html = (batch / 'review-fixed.html').read_text()
        self.assertEqual(html.count('data:image/jpeg;base64,'), 4)
        self.assertEqual(before, {name: c.sha(batch / name) for name in before})
        self.assertEqual(self.encoder.calls, 4)
        self.assertIn('Reviewer name (required)', html)

    def test_repair_viewer_rejects_changed_queue_or_image(self):
        self.run_screen()
        batch = self.base / 'run'
        queue_path = batch / 'queue.json'
        original = queue_path.read_bytes()
        queue_path.write_bytes(original + b' ')
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            s.repair_viewer(batch)
        queue_path.write_bytes(original)
        row = json.loads(original)[0]
        Image.new('RGB', (64, 48), 'green').save(self.root / row['local_image_path'])
        with self.assertRaises(ValueError):
            s.repair_viewer(batch)
        self.assertFalse((batch / 'review-fixed.html').exists())

    def test_upgrade_preserves_embedded_payload_queue_and_backup(self):
        self.run_screen()
        batch = self.base / 'run'
        queue = json.loads((batch / 'queue.json').read_text())
        embedded = {r['candidate_id']: 'data:image/jpeg;base64,AA==' for r in queue}
        s.write_viewer(batch, queue, embedded=embedded)
        original = (batch / 'index.html').read_bytes()
        (batch / 'screening_review.csv').write_text('existing review')
        before = {name: c.sha(batch / name) for name in ('queue.json', 'summary.json', 'screening_scores.csv', 'screening_review.csv')}
        result = s.upgrade_viewer(batch)
        self.assertEqual(result['images'], 4)
        html = (batch / 'index.html').read_text()
        self.assertIn('ArrowRight', html)
        self.assertEqual(html.count('data:image/jpeg;base64,'), 4)
        self.assertEqual(original, Path(result['backup']).read_bytes())
        self.assertEqual(before, {name: c.sha(batch / name) for name in before})
        s.upgrade_viewer(batch)
        self.assertEqual(original, Path(result['backup']).read_bytes())
        self.assertEqual(self.encoder.calls, 4)

    def test_upgrade_rejects_changed_queue(self):
        self.run_screen()
        batch = self.base / 'run'
        before = (batch / 'index.html').read_bytes()
        with (batch / 'queue.json').open('a') as stream:
            stream.write(' ')
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            s.upgrade_viewer(batch)
        self.assertEqual(before, (batch / 'index.html').read_bytes())

    def test_cache_profile_isolation_and_input_safety(self):
        self.run_screen()
        self.encoder.profile['revision'] = 'new'
        result = self.run_screen('second')
        self.assertEqual(result['cache_hits'], 0)
        with self.assertRaises(ValueError):
            s.screen(self.root, self.previous, self.base / 'third', self.root / 'cache.sqlite', self.encoder)


if __name__ == '__main__':
    unittest.main()
