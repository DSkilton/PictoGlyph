import json
import unittest

import numpy as np

from pictoglyphml.experiments.pg_spatial_research.recognition.metrics import aggregate, measure


class PairedRecognitionTests(unittest.TestCase):
    def setUp(self):
        self.truth = [0, 1, 2, 0, -1]
        self.groups = ['A', 'A', 'B', 'B', 'B']
        self.clean = [[0, 2], [1, 0], [2, 1], [1, 0], [2, 0]]
        self.damaged = [[2, 0], [1, 2], [1, 0], [0, 2], [0, 1]]
        self.restored = [[0, 1], [1, 0], [2, 1], [2, 0], [1, 2]]

    def record(self, seed, restored, steps=8):
        return dict(model='nca', train_steps=8, steps=steps, ratio=.4, seed=seed,
                    **measure(self.truth, self.groups, self.clean, self.damaged, restored))

    def test_paired_changes_and_unsupported_truth(self):
        r = self.record(17, np.array(self.restored))
        self.assertEqual((r['n'], r['supported']), (5, 4))
        self.assertEqual((r['clean_top1'], r['damaged_top1'], r['top1']), (.6, .4, .6))
        self.assertEqual((r['clean_top5'], r['damaged_top5'], r['top5']), (.8, .6, .8))
        self.assertEqual((r['fixed'], r['broken'], r['delta_pp']), (2, 1, 20.))
        a, b = r['by_group']['A'], r['by_group']['B']
        self.assertEqual((a['n'], a['top1'], a['damaged_top1'], a['delta_pp']), (2, 1., .5, 50.))
        self.assertEqual((b['n'], b['fixed'], b['broken'], b['delta_pp']), (3, 1, 1, 0.))
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)

    def test_one_prediction_and_unsupported_case(self):
        r = measure([-1], ['C'], [[1]], [[1]], [[0]])
        self.assertEqual((r['n'], r['supported'], r['top5'], r['top1'], r['delta_pp']), (1, 0, 0., 0., 0.))

    def test_reject_invalid_arrays(self):
        for truth, groups, predictions in [([], [], []), ([-2], ['C'], [[0]]), ([1.5], ['C'], [[1]]),
                                           ([0], [], [[1]]), ([0], [' '], [[1]]), ([0], [1], [[1]]),
                                           ([1], ['C'], [0]), ([1], ['C'], [[0, 0]]), ([1], ['C'], [[-1]]),
                                           ([1], ['C'], [[0, 1, 2, 3, 4, 5]]), ([1], ['C'], [[0.8]])]:
            with self.subTest(truth=truth, groups=groups, predictions=predictions), self.assertRaises(ValueError):
                measure(truth, groups, predictions, predictions, predictions)
        with self.assertRaisesRegex(ValueError, 'same shape'):
            measure([1], ['C'], [[1]], [[0, 1]], [[0]])

    def test_aggregate_matches_seeds_without_pooling_images(self):
        a = self.record(17, self.restored)
        b = self.record(42, self.damaged)
        rows = aggregate([a, b, dict(b, steps=16), dict(a, steps=16)])
        self.assertEqual([r['steps'] for r in rows], [8, 16])
        for r in rows:
            self.assertEqual((r['n'], r['seeds'], r['positive_seeds']), (5, 2, 1))
            self.assertEqual((r['mean_top1'], r['mean_fixed'], r['mean_broken']), (.5, 1., .5))
            self.assertEqual((r['min_delta_pp'], r['mean_delta_pp'], r['max_delta_pp']), (0., 10., 20.))
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)
        for bad in ([], [a, a], [a, b, dict(b, steps=16)], [a, dict(b, clean_top1=.9)], [a, dict(b, damaged_top5=.7)]):
            with self.assertRaises(ValueError):
                aggregate(bad)
