import unittest

from pictoglyphml.experiments.pg_spatial_research.recognition.metrics import measure
from pictoglyphml.experiments.pg_spatial_research.robustness.manuscripts import analyse


def record(seed, restored, damaged='00110', **overrides):
    def rank(labels):
        return [[int(label)] for label in labels]
    n = len(restored)
    metrics = measure([0] * n, ['A'] * 4 + ['B'] * (n - 4), rank('0' * n), rank(damaged), rank(restored))
    return dict(metrics, seed=seed, ratio=.4, model='nca', train_steps=8, steps=16) | overrides


class ManuscriptTests(unittest.TestCase):
    def test_weighting_and_paired_contrasts(self):
        runs = [record(17, '00001'), record(42, '00011'),
                record(42, '00110', model='cnn', train_steps=1, steps=1),
                record(17, '00000', model='cnn', train_steps=1, steps=1),
                record(17, '00001', train_steps=16), record(42, '00011', train_steps=16)]
        groups, contrasts = analyse(runs)
        self.assertEqual(analyse(reversed(runs)), (groups, contrasts))
        a = next(r for r in groups if r['group'] == 'A' and r['train_steps'] == 8)
        self.assertEqual((a['n'], a['seeds'], a['shape']), (4, 2, 'square'))
        self.assertEqual((a['mean_top1'], a['mean_fixed'], a['mean_broken']), (.875, 1.5, 0))
        by_key = {(r['reference'], r['group']): r for r in contrasts}
        first = by_key['damaged', 'A']
        self.assertEqual((first['mean_delta_pp'], first['equal_group_delta_pp'], first['pooled_delta_pp']),
                         (37.5, -31.25, 10))
        self.assertEqual(first['without_group_delta_pp'], -100)
        self.assertEqual(by_key['damaged', 'B']['without_group_delta_pp'], 37.5)
        cnn = by_key['cnn-1-1', 'A']
        self.assertEqual((cnn['positive_seeds'], cnn['negative_seeds'], cnn['tied_seeds']), (1, 0, 1))
        self.assertEqual((cnn['min_delta_pp'], cnn['mean_delta_pp'], cnn['max_delta_pp']), (0, 12.5, 25))
        self.assertEqual(by_key['nca-16-16', 'A']['tied_seeds'], 2)

    def test_single_group_and_separate_damage_controls(self):
        rows = [record(17, '0000', '0011'), record(17, '0011', '0000', shape='edge')]
        groups, contrasts = analyse(rows)
        self.assertEqual([r['mean_delta_pp'] for r in groups], [-50, 50])
        self.assertTrue(all(r['without_group_delta_pp'] is None for r in contrasts))

    def test_reject_unpaired_comparisons(self):
        a = record(17, '00001')
        for bad in ([], [a, a], [a, record(42, '00001', steps=8)], [a, record(42, '00001', '00000')],
                    [a, record(42, '0000', '0011')], [dict(a, n=6)]):
            with self.assertRaises(ValueError):
                analyse(bad)
