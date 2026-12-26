import unittest

from pictoglyphml.experiments.pg_context_learning import sign_windows as w


class SignTests(unittest.TestCase):
    def test_gaps_and_overlap(self):
        self.assertEqual(w.pairs("|αβ|γδ|αβ"), ["αβ", "γδ"])
        mapping = {i: {i, i+1} for i in range(14)}
        full = w.partition(mapping, 7, "full")
        self.assertTrue({0, 1, 6, 7, 8}.isdisjoint(full))
        self.assertEqual(w.opposite(mapping, 7), 0)
        with self.assertRaises(ValueError):
            w.partition({**mapping, 0: {8}}, 7, "full")
        for arm in w.ARMS[:-1]:
            self.assertLess(set(w.partition(mapping, 7, arm)), set(full))

    def test_held_targets_have_no_vote_and_unseen_abstain(self):
        patterns = {1: {"A"}, 2: {"B"}, 3: {"A", "C"}}
        words = {1: {"x"}, 2: {"y"}, 3: {"z"}}
        def run():
            return list(w._rank(patterns, words, [1, 2], 3, "cpu"))
        before = run()
        words[3] = {"y"}
        self.assertEqual(run(), before)
        ranks = {r["signs"]: r["predicted"] for r in before if r["method"] == "cooccurrence"}
        self.assertEqual(ranks, {"A": ["x"], "C": []})
