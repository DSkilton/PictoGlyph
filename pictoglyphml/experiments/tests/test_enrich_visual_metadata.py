import tempfile
import unittest
from pathlib import Path

from PIL import Image
from pictoglyphml.experiments.enrich_visual_metadata import ScoreCache, enrich_row, group_scores, interpret


class VisualEnrichmentTests(unittest.TestCase):
    def test_grouping(self):
        groups = [('writing', 'inscription', 'a'), ('writing', 'inscription', 'b'), ('material', 'stone', 'c')]
        self.assertEqual(group_scores(groups, [0.2, 0.8, 0.6]), {'writing': {'inscription': 0.8}, 'material': {'stone': 0.6}})
        with self.assertRaises(ValueError):
            group_scores(groups, [0.2, float('nan'), 0.6])

    def test_candidate_and_abstention(self):
        scores = {'writing': {'inscription': 0.8, 'facsimile': 0.4, 'web_asset': 0.2}, 'material': {'stone': 0.8, 'clay': 0.2, 'other_or_unclear': 0.3}}
        positive = {'inscription', 'facsimile'}
        def run(width=100):
            return interpret(scores, width, 100, 0.06, 0.06, positive)
        self.assertEqual(run()['visual_material_candidate'], 'stone')
        self.assertEqual(run(20)['visual_material_candidate'], 'UNKNOWN')
        scores['writing']['facsimile'] = 0.9
        self.assertEqual(run()['visual_material_candidate'], 'UNKNOWN')
        scores['writing']['facsimile'] = 0.4
        scores['material']['clay'] = 0.79
        self.assertEqual(run()['visual_material_candidate'], 'UNKNOWN')

    def test_resume_deduplicate_and_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            a = root / 'a.png'
            b = root / 'b.png'
            Image.new('RGB', (100, 100)).save(a)
            b.write_bytes(a.read_bytes())
            calls = []
            def infer(image):
                calls.append(image.size)
                return {'visual_material_candidate': 'stone'}
            cache = ScoreCache(root / 'cache.db')
            try:
                first = enrich_row({'image_path': str(a), 'material': 'clay'}, root, cache, 'config1', 'revision', infer, 100000)
                self.assertEqual(first['material'], 'clay')
                self.assertEqual(first['visual_status'], 'SCORED')
                cache.close()
                cache = ScoreCache(root / 'cache.db')
                second = enrich_row({'image_path': str(b), 'material': 'paper'}, root, cache, 'config1', 'revision', infer, 100000)
                self.assertEqual(second['visual_cache_hit'], 'true')
                self.assertEqual(second['material'], 'paper')
                self.assertEqual(len(calls), 1)
                facsimile = enrich_row({'image_path': str(b), 'image_kind': 'facsimile'}, root, cache, 'config1', 'revision', infer, 100000)
                self.assertEqual(facsimile['visual_material_candidate'], 'UNKNOWN')
                self.assertEqual(facsimile['visual_material_reason'], 'source_kind_not_original_surface')
                self.assertEqual(len(calls), 1)
                self.assertEqual(enrich_row({'image_path': str(b)}, root, cache, 'config1', 'revision', infer, 100000)['visual_material_candidate'], 'stone')
                enrich_row({'image_path': str(b)}, root, cache, 'config2', 'revision', infer, 100000)
                self.assertEqual(len(calls), 2)
                missing = enrich_row({'image_path': str(root / 'missing.png')}, root, cache, 'config1', 'revision', infer, 100000)
                self.assertEqual(missing['visual_status'], 'ERROR')
                bad = root / 'bad.png'
                bad.write_bytes(b'not an image')
                self.assertEqual(enrich_row({'image_path': str(bad)}, root, cache, 'config1', 'revision', infer, 100000)['visual_status'], 'ERROR')
            finally:
                cache.close()


if __name__ == '__main__':
    unittest.main()
