from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pictoglyphml.experiments.pg_unified import engine, features as f, ranking as r


def row(i, name="linear-a", split="train", tokens="ABCA"):
    return dict(corpus=name, group=f"{name}:{i}", split=split, site="ABC", sequences=[list(tokens), ["D", "B"]])


class GraphTests(unittest.TestCase):
    def test_memory_never_crosses_gaps_and_target_does_not_enter_its_features(self):
        table = f.Evidence(f.build([row(1), row(2)]))
        panel = list(f.questions([row(3, split="validation")]))
        self.assertEqual(len(panel), 6)
        self.assertFalse(any(q.left[-1] == "A" and q.target == "D" for q in panel))
        q = next(q for q in panel if q.task == "missing")
        a, b = table.features([q, replace(q, target="ZZ")])
        np.testing.assert_array_equal(a, b)
        self.assertEqual(table.explain(q, "D")["after_left"], 0)
        self.assertEqual(table.explain(q, "B")["frame"], 2)
        self.assertEqual(table.explain(q, "B")["metadata"], {"site": 4})
        missing = replace(q, attrs=("unknown", "", "", ""))
        self.assertFalse(table.features([missing])[:, :, f.META_START:].any())
        self.assertTrue(a[:, f.META_START:].any())

    def test_boundaries_partitions_and_parent_exclusion(self):
        with self.assertRaises(ValueError):
            f.build([row(0, split="validation")])
        with self.assertRaises(ValueError):
            f.build([row(0), row(1, name="indus")])
        for bad in [row(1), row(2, split="test"), dict(row(3), sequences=[[]])]:
            with self.assertRaises(ValueError):
                f.partition([row(1), row(4, split="validation"), bad])
        with self.assertRaises(ValueError):
            r.training([row(1)], [row(1)], np.random.default_rng(1))

    def test_parallel_and_fold_integrity(self):
        a, b = row(9, "rosetta-G"), row(9, "rosetta-D", "validation")
        self.assertEqual(f.fold(a), f.fold(b))
        with self.assertRaises(ValueError):
            f.partition([a, b])
        data = [row(i) for i in range(80)]
        chunks, base, held = r.cross_fit(data)
        self.assertEqual(sum(len(b.x) for b in chunks), len(base) * 6)
        self.assertTrue(all(f.fold(x) for x in base))
        self.assertTrue(all(not f.fold(x) for x in held))

    def test_equivariant_scores_under_new_catalogue_codes(self):
        a = f.Evidence(f.build([row(0),row(1)]))
        b = f.Evidence(f.build([dict(row(0), sequences=[list("wbaw"),list("zb")]),
                                dict(row(1), sequences=[list("wbaw"),list("zb")])]))
        x = list(f.questions([row(2)]))[1]
        y = replace(x, left=("w",), right=("a","w"), target="b")
        np.testing.assert_array_equal(a.features([x]), b.features([y])[:, [2,1,0,3]])
        self.assertEqual(a.features([x]).shape[2], len(f.FEATURES))

    def test_sampler_has_no_target_duplicates_or_positions_available_to_ranker(self):
        for width in (2, 12, 90):
            labels = np.arange(60) % width
            result = r.candidates(labels, width, np.random.default_rng(12))
            np.testing.assert_array_equal(result[:, 0], labels)
            self.assertTrue(all(len(set(x)) == min(width, r.CHOICES) for x in result))
        net = r.Ranker()
        x = torch.rand((21, 15, len(f.FEATURES)))
        self.assertTrue(torch.allclose(net(x.flip(1)), net(x).flip(1)))

    def test_fractional_credit_unseen_and_calibration(self):
        a = np.array([[.2, .4, .4], [.1, .8, .1], [.3, .3, .4]])
        np.testing.assert_allclose(r.credit(a, np.array([1, -1, 0])), [.5, 0., 0.])
        np.testing.assert_allclose(r.credit(a, np.array([1, -1, 0]), 2), [1., 0., .5])
        panel = list(f.questions([row(i) for i in range(8)]))
        y = np.zeros(len(panel), dtype=int)
        good = np.tile([.9, .1], (len(panel), 1))
        bad = good[:, ::-1]
        gate = r.gate(panel, y, bad, good)
        self.assertEqual(gate["route"], "specialist")
        self.assertGreater(gate["weight"], .5)
        self.assertEqual(r.gate(panel, y, good, good)["route"], "shared")
        self.assertEqual(r.gate(panel, y, good, good)["weight"], .5)
        self.assertEqual(r.gate(panel, y - 1, good, bad)["weight"], 0.)
        self.assertEqual(r.gate(panel[:6]*8, y, bad, good)["route"], "shared")
        gate.update(weight=.25)
        np.testing.assert_allclose(r.combine(bad, good, gate, "soft"), .75*bad+.25*good)
        np.testing.assert_array_equal(r.combine(bad, good, gate, "hard"), good)


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_loop_checkpoint_and_routes(self):
        names = ("linear-a", "rosetta-H", "egyptian-tomb-texts")
        data = [row(i, name) for name in names for i in range(50)]
        data.extend(row(51, name, "validation", "AZC") for name in names)
        with TemporaryDirectory() as d, patch.object(r, "EPOCHS", 1):
            path = Path(d) / "model.pt"
            engine.run(data, dict(corpora=dict.fromkeys(names), reserved_test_evaluated=False), "cpu", path.parent)
            bundle = engine._load(path)
            self.assertEqual(len(bundle["specialists"]), 2)
            self.assertEqual(set(bundle["memories"]), set(names))
            self.assertNotIn("Z", bundle["memories"]["linear-a"]["vocab"])
            for mode in ("shared", "specialist", "soft", "hard"):
                out = engine.predict(path, names[0], ["A"], ["C"], {"site": "ABC"}, mode=mode)
                self.assertEqual(out["task"], "missing")
                self.assertEqual(out["predictions"][0]["token"], "B")
                self.assertAlmostEqual(sum(p["probability"] for p in out["predictions"]), 1., places=5)
            self.assertEqual(engine.predict(path, "auto", ["A"], [], {})["status"], "abstain")
            self.assertEqual(engine.predict(path, names[1], ["A"], [], {})["unit"], "word")
            with self.assertRaises(ValueError):
                engine.predict(path, "maya", ["A"], [], {})
            with self.assertRaises(ValueError):
                engine.predict(path, names[0], ["A"], [], {"gold": "Z"})
            self.assertTrue((path.parent / "index.html").is_file())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_fit_and_score(self):
        dataset = [row(i) for i in range(80)]
        model, _ = engine.learn({"linear-a": dataset}, "cuda")
        table = f.Evidence(model["memories"]["linear-a"])
        queries = list(f.questions(dataset[:1]))
        ranker = engine._restore(model["shared"])
        expected = r.score(table, queries, ranker, ranker)["shared"]
        ranker.cuda()
        actual = r.score(table, queries, ranker, ranker)["shared"]
        np.testing.assert_allclose(expected, actual, atol=1e-5)
