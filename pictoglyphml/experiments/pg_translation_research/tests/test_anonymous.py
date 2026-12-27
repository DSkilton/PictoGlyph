import unittest

import numpy as np
from pictoglyphml.experiments.pg_translation_research import anonymous


class AnonymousTests(unittest.TestCase):
    def test_names_and_spelling_never_vote(self):
        pairs = [([1, 2, 2], [10, 11]), ([2], [11]), ([1], [10])]
        predict, order = anonymous._fit(pairs, "cpu", 0)
        alt, _ = anonymous._fit([([str(-i) for i in reversed(x)], [j + 100 for j in y]) for x, y in pairs], "cpu", 0)
        first = predict([1, 2, 3], [10, 11, 12])[0]
        other = alt(["-1", "-2", "-3"], [110, 111, 112])[0]
        self.assertTrue(all(i != j for i, j in enumerate(order)))
        self.assertEqual(first["recurrence"][0].argmax(), 0)
        np.testing.assert_equal(first["recurrence"][2], 0)
        np.testing.assert_equal(first["frequency"][2], 0)
        for key in first:
            np.testing.assert_allclose(first[key], other[key])

    def test_scoring_links_do_not_change_rankings(self):
        x = {k: [1, k + 20] for k in range(13)}
        y = {k: [10, k + 40] for k in x}
        def result(j, arm):
            return anonymous._direction(x, y, {k: {0: {j}} for k in x}, arm, "cpu")
        rows, audit = result(0, "full")
        other, _ = result(1, "full")
        chosen, splits = result(0, "selected-42")
        self.assertEqual(len(rows), len(x))
        self.assertEqual([r["section"] for r in chosen], [r["section"] for r in rows])
        for left, right in zip(audit, splits):
            self.assertEqual(left["held"], right["held"])
            self.assertTrue(set(right["train"]) < set(left["train"]))
            self.assertFalse(set(left["train"]) & set(left["held"]))
        for a, b in zip(rows, other):
            for key in a["methods"]:
                self.assertEqual(a["methods"][key]["first"], b["methods"][key]["first"])
            self.assertEqual(a["methods"]["chance"]["top1"], .5)
        with self.assertRaises(ValueError):
            result(-1, "full")
