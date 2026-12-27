import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pictoglyphml.experiments.pg_symbol_research import blind


def record(group, split, *parts):
    return dict(group=group, split=split, ordered=True, tokens=list(''.join(parts)), sequences=[list(s) for s in parts])


class BlindTests(unittest.TestCase):
    def test_relabelling_cannot_change_context_or_recovery(self):
        def infer(a, b):
            train = [record('a', 'train', a, b)]
            ids, stream = blind._encode(train)
            self.assertEqual(list(ids.values()), list(range(len(ids))))
            fit = blind._fit(stream, 'cpu')
            return fit[-1], blind._scores(fit, [(0, 1), (1, 0), (-1, -1)])
        for x, y in zip(infer('αββδε', 'εβδ'), infer('ZCCAB', 'BCA')):
            np.testing.assert_array_equal(x, y)

    def test_boundaries_unknowns_and_ties(self):
        fit = blind._fit([[0, 1], [2, 1]], 'cpu')
        np.testing.assert_allclose(fit[2][1], fit[0])
        np.testing.assert_allclose(blind._scores(fit, [(-1, -1)])[0], fit[0])
        np.testing.assert_allclose(blind._credit(np.ones((2, 4)), np.array([-1, 1]), 3), [0, .75])
        self.assertEqual(blind._auc([1, 1, 0], [.1, .1, .1]), .5)

    def test_held_targets_are_scored_with_fixed_denominator(self):
        train = [record('1', 'train', 'αβεδαβεδ')]
        with tempfile.TemporaryDirectory() as td:
            for t in ['β', 'ω']:
                val = [record('2', 'validation', 'α'+t+'ε', 'α', 'δ', 'β')]
                scores = blind._run('sicily-greek', train, val, 'cpu', Path(td))
                self.assertEqual(scores[0]['n'], 1)
                if t == 'ω':
                    self.assertEqual(scores[0]['value'], 0)
                    self.assertEqual(scores[-1]['status'], 'BLOCKED_DATA')
                    self.assertEqual(json.loads((Path(td)/'sicily-greek-recovery.json').read_text())['unseen_targets'], 1)
                else:
                    self.assertEqual(scores[-2]['n'], 6)
                    self.assertEqual(scores[-1]['n'], 4)

    def test_global_and_within_controls_preserve_training_frequencies(self):
        for draw in blind._permutations([[0, 1], [1, 2]], 'cpu', 3):
            for fit in draw.values():
                np.testing.assert_allclose(fit[0], [.25, .50, .25])

    def test_reserved_and_unordered(self):
        bad = record('a', 'test', 'abc')
        with self.assertRaises(ValueError):
            blind.p49({'sicily-greek': [bad]}, 'full', 'cpu', None)
        with self.assertRaises(ValueError):
            blind._encode([dict(bad, ordered=False)])
