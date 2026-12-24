import json
import unittest

from pictoglyphml.experiments.pg_spatial_research.robustness.confidence import assess


class ConfidenceTests(unittest.TestCase):
    def test_controls_and_gates(self):
        rows = assess([0, 1, 2, 0, -1], ['A'] * 5, [1, 1, 1, 0, 0], [0, 2, 2, 0, 1],
                      [.2, .6, .9, .3, .4], [.8, .65, .6, .8, .95])
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)
        by_name = {r['policy']: r for r in rows}
        self.assertNotIn('lomo_exploratory', by_name)
        self.assertEqual(by_name['damaged']['top1'], .4)
        self.assertEqual(by_name['restored']['top1'], .6)
        self.assertEqual(by_name['margin_0']['broken'], 1)
        gate = by_name['margin_10']
        self.assertEqual((gate['n'], gate['changed'], gate['accepted_changes'], gate['rejected_changes']), (5, 4, 2, 2))
        self.assertEqual((gate['fixed'], gate['broken'], gate['avoided_breaks'], gate['missed_fixes']), (1, 0, 1, 1))
        self.assertEqual((gate['acceptance_rate'], gate['accepted_top1'], gate['fallback_top1']), (.5, .5, .5))
        self.assertEqual((gate['top1'], gate['delta_pp']), (.6, 20.))

    def test_strict_gain_and_no_disagreements(self):
        rows = assess([0, 0, 0], ['A'] * 3, [1] * 3, [0] * 3, [.5] * 3, [.5, .6, .7])
        self.assertEqual([r['accepted_changes'] for r in rows], [0, 3, 2, 1, 0])
        for r in assess([0], ['A'], [0], [0], [.1], [.9]):
            self.assertEqual((r['acceptance_rate'], r['accepted_top1'], r['fallback_top1']), (None, None, None))
            self.assertEqual(r['top1'], 1.)

    def test_holdout_cannot_change_own_policy(self):
        def evaluate(truth):
            rows = assess(truth, ['A', 'A', 'B', 'B'], [0] * 4, [1] * 4, [.5] * 4, [.8, .3, .65, .55])
            return rows[-1], json.loads(rows[-1]['fold_choices'])

        gate, choices = evaluate([0, 0, 1, 0])
        self.assertEqual(choices, {'A': 'margin_10', 'B': 'damaged'})
        self.assertEqual((gate['fixed'], gate['broken'], gate['top1']), (0, 1, .5))
        _, changed = evaluate([1, 1, 1, 0])
        self.assertEqual(changed, {'A': 'margin_10', 'B': 'restored'})

    def test_reject_malformed_inputs(self):
        for index, value in [(0, [-2]), (1, [' ']), (1, [1]), (2, [-1]), (3, [0.5]), (4, [[.5]]),
                             (4, [float('nan')]), (5, [-.1]), (5, [1.01]), (5, [])]:
            args = [[1], ['A'], [0], [1], [.2], [.9]]
            args[index] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                assess(*args)
