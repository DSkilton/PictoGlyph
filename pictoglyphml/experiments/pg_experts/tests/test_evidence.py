import io
import unittest

import numpy as np
import torch

from pictoglyphml.experiments.pg_experts import evidence as e


def panel(answer="X"):
    rows = [dict(corpus="linear-a", group=key, sequences=[list(run)], site=site, split=split)
            for key, run, site, split in (
                ("1", "aXz", "s1", "train"), ("2", "bYw", "s2", "train"),
                ("3", "a" + answer + "z", None, "validation"),
                ("4", "b" + answer + "w", "unknown", "validation"),
                ("5", "z" + answer + "a", "s1", "validation"),
                ("6", "?" + answer + "?", "s2", "validation"))]
    parts = e.features.partition(rows)
    data = e.p123._data(parts, "full")["linear-a"]
    ref = e.p138._reference(parts["linear-a"]["train"], data)
    attrs = [e.features.metadata(row) for row in parts["linear-a"]["validation"]]
    return ref, data["validation"][0], attrs


class EvidenceTests(unittest.TestCase):
    def test_directed_edges_and_unsupported_context(self):
        ref, x, attrs = panel()
        scores = e.statistical(ref, x, attrs)
        for matrix in scores.values():
            np.testing.assert_allclose(matrix.sum(1), 1)
        i, j = map(ref["tokens"].index, ("X", "Y"))
        np.testing.assert_allclose(scores["graph"][:, i], [9/13, 4/13, .5, .5])
        np.testing.assert_allclose(scores["graph"][:, j], [4/13, 9/13, .5, .5])
        np.testing.assert_array_equal(scores["metadata"][:2], scores["counts"][:2])
        self.assertGreater(scores["metadata"][2, i], scores["counts"][2, i])
        self.assertGreater(scores["metadata"][3, j], scores["counts"][3, j])

    def test_holdout_answers_do_not_vote(self):
        a = e.statistical(*panel("X"))
        b = e.statistical(*panel("?"))
        for expert in ("counts", "graph", "metadata", "frequency"):
            np.testing.assert_array_equal(a[expert], b[expert])

    def test_reference_and_query_alignment(self):
        ref, x, attrs = panel()
        with self.assertRaises(ValueError):
            e.statistical(ref, x, attrs[:-1])
        x[0, 4] = len(ref["tokens"])
        with self.assertRaises(ValueError):
            e.statistical(ref, x, attrs)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.scores = dict(a=np.array([[.9, .1], [.4, .6]]), b=np.array([[.6, .4], [.1, .9]]),
                           c=np.full((2, 2), .5))
        self.target = np.array([0, 1])
        self.gate = e.fit_gate([(self.scores, self.target)])

    def test_adaptive_gate_and_static_controls(self):
        routes = e.route(self.gate, self.scores)
        self.assertEqual(set(routes), {"equal", "static", "soft", "hard", "top2"})
        for method, (p, w) in routes.items():
            np.testing.assert_allclose(p.sum(1), 1)
            np.testing.assert_allclose(w.sum(1), 1)
            expected = sum(m * w[:, [i]] for i, m in enumerate(self.scores.values()))
            np.testing.assert_allclose(p, expected)
            k = dict(hard=1, top2=2).get(method, 3)
            self.assertTrue((np.count_nonzero(w, 1) == k).all())
        np.testing.assert_allclose(routes["equal"][1], 1/3)
        np.testing.assert_allclose(*routes["static"][1])
        np.testing.assert_array_equal(routes["hard"][1], [[1, 0, 0], [0, 1, 0]])
        self.assertGreater(routes["soft"][0][0, 0], routes["static"][0][0, 0])

    def test_frozen_reload_and_batch_independence(self):
        buf = io.BytesIO()
        torch.save(self.gate, buf)
        buf.seek(0)
        copy = torch.load(buf, weights_only=True)
        first = e.route(copy, {k: m[:1] for k, m in self.scores.items()})
        for name, (p, w) in e.route(self.gate, self.scores).items():
            np.testing.assert_allclose(p[:1], first[name][0])
            np.testing.assert_allclose(w[:1], first[name][1])

    def test_shared_gate_different_vocabularies_and_stream_balance(self):
        second = {key: np.pad(m, ((0, 0), (0, 1))) for key, m in self.scores.items()}
        first = self.scores, self.target
        second_target = self.target[::-1]
        a = e.fit_gate([first, (second, second_target)])
        repeated = {k: np.tile(m, (3, 1)) for k, m in second.items()}
        b = e.fit_gate([first, (repeated, np.tile(second_target, 3))])
        for param in ("static", "soft"):
            np.testing.assert_allclose(a[param], b[param], atol=1e-9)
        np.testing.assert_array_equal(e.route(a, second)["soft"][0][:, -1], 0)

    def test_unseen_targets_and_deterministic_ties(self):
        tied = {key: self.scores["a"] for key in self.scores}
        gate = e.fit_gate([(tied, self.target), (self.scores, np.array([-1, -1]))])
        self.assertEqual((gate["calibration_rows"], gate["supported_rows"]), (4, 2))
        routes = e.route(gate, tied)
        np.testing.assert_array_equal(routes["hard"][1][0], [1, 0, 0])
        np.testing.assert_array_equal(routes["top2"][1][0], [.5, .5, 0])
        with self.assertRaises(ValueError):
            e.fit_gate([(tied, np.array([-1, -1]))])

    def test_malformed_data(self):
        for bad in (dict(reversed(list(self.scores.items()))), dict(self.scores, a=np.ones((3, 2))),
                    dict(self.scores, b=np.full((2, 2), np.nan)), dict(self.scores, c=np.ones((2, 2)))):
            with self.assertRaises(ValueError):
                e.route(self.gate, bad)
        for target in (np.array([0, 2]), np.array([-2, 0]), np.array([.5, 1.0]), np.array([0])):
            with self.assertRaises(ValueError):
                e.fit_gate([(self.scores, target)])
        with self.assertRaises(ValueError):
            e.route(dict(self.gate, soft=[[1]]), self.scores)
