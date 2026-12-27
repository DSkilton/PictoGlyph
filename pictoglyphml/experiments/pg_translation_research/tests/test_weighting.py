import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_translation_research import weighting as w


class WeightTests(unittest.TestCase):
    def test_mixture_and_omissions(self):
        rng = np.random.default_rng(45)
        samples = [(rng.normal(size=(n, 4)), rng.normal(size=10), [0, 1]) for n in (5, 7, 3, 4)]
        models = {"constant": w._learn(samples, "cpu", False), "adaptive": w._learn(samples, "cpu", True)}
        x, vector, _ = samples[0]
        votes, weights = w._predict(x, vector, models)
        for coeff in weights.values():
            self.assertTrue(np.all(coeff >= 0))
            self.assertAlmostEqual(coeff.sum(), 1)
        np.testing.assert_allclose(votes["equal"], x.mean(axis=1))
        np.testing.assert_allclose(votes["without_position"], x[:, 1:] @ weights["adaptive"][1:])
        second = w._predict(x, -vector, models)[1]
        np.testing.assert_allclose(weights["constant"], second["constant"])
        self.assertFalse(np.allclose(weights["adaptive"], second["adaptive"]))
        with self.assertRaises(ValueError):
            w._learn([(x, vector, [len(x)])], "cpu", True)

    def test_calibration_uses_only_selected_sections(self):
        ids = list(range(12))
        corpus = SimpleNamespace(texts={s: {k: (k, k) for k in ids} for s in "DG"},
                                 forms={s: {k: f"word{k}" for k in ids} for s in "DG"},
                                 gold={("D", "G", k): {0: {0}} for k in ids})

        def features(links, queries, device):
            trained = {x for x, _ in links}
            self.assertFalse(trained.intersection(x[0] for x, y, i in queries))
            self.assertNotIn("word11", trained)
            return [(None, None)] * len(queries)

        with patch.object(w, "_features", side_effect=features):
            samples, folds = w._calibration(corpus, "DG", ids[:-1], "cpu")
        self.assertEqual(len(samples), 11)
        self.assertEqual(sorted(x for f in folds for x in f["calibration"]), ids[:-1])

    def test_hidden_word_offsets_do_not_change_weights_or_predictions(self):
        clauses = [SimpleNamespace(key="C", demotic=("abc", "def"), greek={"kom": ("xy", "zz")})]
        def predict(j):
            spec = [dict(id="C", d_index=0, g_offset=j, panel="original"),
                    dict(id="C", d_index=1, g_offset=1-j, panel="direct")]
            return w._direction(None, clauses, spec, "full", "cpu", "DG")[1]
        samples = [(np.eye(4), np.ones(10), [i]) for i in (1, 2)]
        with patch.object(w.model, "fit", return_value=SimpleNamespace(train=[1, 2])), \
             patch.object(w, "_calibration", return_value=(samples, [])), \
             patch.object(w.roles, "_links", return_value=[("abc", "xy"), ("def", "zz")]):
            a, b = predict(0), predict(1)
        for before, after in zip(a, b):
            self.assertNotEqual(before["expected"], after["expected"])
            self.assertEqual(before["weights"], after["weights"])
            self.assertEqual(before["scaled_candidates"], after["scaled_candidates"])
            self.assertEqual(before["methods"]["adaptive"]["winners"], after["methods"]["adaptive"]["winners"])
