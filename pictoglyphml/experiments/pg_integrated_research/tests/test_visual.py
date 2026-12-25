import json
import unittest

import numpy as np

from pictoglyphml.experiments.pg_integrated_research import visual


def sample(group, text, split='train'):
    return dict(group=group, split=split, tokens=list(text), ordered=True, sequences=[list(text)])


class VisualTests(unittest.TestCase):
    def setUp(self):
        self.train = [sample(f'g{i}', 'αβααββαβ') for i in range(6)]
        self.val = [sample('held', 'αβγωζ', 'validation')]
        self.latin = [sample(f'l{i}', 'ABAABBAB') for i in range(6)]

    def test_render_supported_scripts_no_shared_mutation(self):
        for letter in ['α', 'ϝ', 'Ω', 'A', 'Z']:
            ink = visual.render(letter)
            self.assertEqual(ink.shape, (32, 32))
            self.assertEqual(ink.dtype, np.float32)
            self.assertTrue(0 <= ink.min() < ink.max() <= 1)
            ink[:] = 0
            self.assertGreater(visual.render(letter).sum(), 0)
        for invalid in ['Ж', '', 'ß', 'word']:
            with self.assertRaises(ValueError):
                visual.render(invalid)

    def test_no_latin_is_a_font_control(self):
        result = visual.run(self.train, self.val, 17)
        self.assertEqual(result['n'], 3)
        self.assertEqual(result['baseline'], 1 / 26)
        self.assertEqual({r['greek'] for r in result['unscored']}, {'γ', 'ω'})
        self.assertIsNone(result['neighbour_top1'])
        self.assertEqual(result['value'], result['shape_top1'])
        self.assertEqual(result, visual.run(self.train[:1], self.val, 17))
        json.dumps(result, allow_nan=False)

    def test_neighbour_support_does_not_filter_validation(self):
        result = visual.run(self.train, self.val, 17, self.latin)
        self.assertEqual(result['n'], 3)
        self.assertEqual(result['supported_anchors'], 2)
        self.assertLessEqual(result['neighbour_top1'], 2 / 3)
        self.assertEqual(result, visual.run(self.train, [sample('held', 'ζαβαβγω', 'validation')], 17, self.latin))
        json.dumps(result, allow_nan=False)

    def test_partition_guards_and_no_anchors(self):
        for train, val, latin in [(self.train, self.val, self.val), (self.val, self.val, []),
                                  (self.train, [sample('g1', 'α', 'validation')], []),
                                  (self.train, [sample('test', 'ζ', 'test')], [])]:
            with self.assertRaises(ValueError):
                visual.run(train, val, 17, latin)
        empty = visual.run(self.train, [sample('held', 'γπω', 'validation')], 1)
        self.assertEqual(empty['status'], 'BLOCKED_DATA')
        self.assertIsNone(empty['value'])
