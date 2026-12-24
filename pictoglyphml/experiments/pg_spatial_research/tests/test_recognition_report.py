import unittest
from base64 import b64encode
from io import BytesIO

from PIL import Image

from pictoglyphml.experiments.pg_spatial_research.recognition.metrics import aggregate, measure
from pictoglyphml.experiments.pg_spatial_research.recognition.report import render


class RecognitionReportTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for ratio in (.6, .4, .25):
            for seed in (17, 42, 73):
                for steps in (8, 16):
                    restored = [[0], [1]] if steps == 16 else [[1], [0]]
                    results = measure([0, 1], ['a', 'b'], [[0], [1]], [[1], [1]], restored)
                    rows.append(dict(model='nca', train_steps=8, steps=steps, seed=seed, ratio=ratio, **results))
        self.summaries = aggregate(rows)

    def test_grouped_paired_metrics(self):
        page = render(self.summaries, [])
        self.assertLess(page.index('25% mask setting'), page.index('40% mask setting'))
        self.assertLess(page.index('40% mask setting'), page.index('60% mask setting'))
        self.assertIn('same 2 validation glyphs', page)
        self.assertIn('8 → 16', page)
        self.assertEqual(page.count('>3/3<'), 3)
        self.assertEqual(page.count('>0/3<'), 3)
        self.assertEqual(page.count('>+50.00<'), 3)
        self.assertEqual(page.count('>-50.00<'), 3)
        self.assertNotIn('<details>', page)
        self.assertNotIn('<script', page)

    def test_private_examples(self):
        buf = BytesIO()
        Image.new('L', (48, 16)).save(buf, 'PNG')
        uri = 'data:image/png;base64,' + b64encode(buf.getvalue()).decode()
        example = dict(model='nca', train_steps=8, steps=16, seed=17, ratio=.4,
                       outcome='fixed', truth='あ', clean='<tag>', damaged='か', restored='あ', image=uri)
        page = render(self.summaries, [example, dict(example, image='https://invalid.test/x.png'),
                                       dict(example, image=uri + '" onerror="bad'), dict(example, image=None)])
        self.assertIn('あ', page)
        self.assertIn('&lt;tag&gt;', page)
        self.assertIn(uri, page)
        self.assertEqual(page.count('<img '), 1)
        self.assertEqual(page.count('<details>'), 1)
        self.assertNotIn('onerror', page)
        self.assertNotIn('https://', page)

    def test_empty_results(self):
        with self.assertRaises(ValueError):
            render([], [])
