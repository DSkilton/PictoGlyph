from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from pictoglyphml.experiments.pg_graph_research import models as m


def row(n, text, site=m.SITE, split="train"):
    return dict(group=f"linear-a:T {n}", split=split, sequences=[list(seq) for seq in text.split()], site=site)


def fixture(answer="Y"):
    train = [row(i, "ABCDA" + chr(97 + i)) if i % 2 else row(i, "BDCAB" + chr(97 + i), "other") for i in range(20)]
    held = [row(20, "ABC" + answer, split="validation"), row(21, "WZ", "other", "validation")]
    return {"linear-a": train + held}


class GraphTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.stage = Path(directory.name)

    def evaluate(self, phase, data, arm="full"):
        rows = m.run(phase, data, arm, "cpu", self.stage)
        info = json.loads((self.stage / (phase.lower() + ".json")).read_text())
        self.assertFalse(info["reserved_test_evaluated"])
        return rows, info["scripts"]["linear-a"]

    def test_restricted_inputs(self):
        for change in (dict(split="test"), dict(group="linear-a:T 0"), dict(ordered=False)):
            data = fixture()
            data["linear-a"][-1].update(change)
            with self.assertRaises(ValueError):
                self.evaluate("P112", data)
        with self.assertRaises(ValueError):
            m._state([row(2, "AB", split="validation")])
        with self.assertRaises(ValueError):
            m._counts(dict(split="validation", edges=[]))

    def test_support_and_boundaries(self):
        state = m._state([row(1, "ABAB CD CD"), row(2, "CD")])
        self.assertEqual(m._counts(state), {("A", "B"): 2, ("B", "A"): 1, ("C", "D"): 3})
        self.assertEqual(m._counts(state, 2), {("C", "D"): 3})

    def test_tied_winners_fallback_unseen_and_equal_parent_weights(self):
        fit = m._fit({("A", "B"): 3, ("A", "C"): 3}, "neighbours", "cpu")
        cases = m._cases([row(1, "AB AC DB"), row(2, "DQ")])
        score = m._credit(fit, cases)
        self.assertEqual(score["per_parent"], [.5, 0])
        self.assertEqual(score["top1"], .375)
        self.assertEqual((score["unseen_targets"], score["fallback_queries"]), (1, 2))

    def test_shuffle_preserves_incoming_and_outgoing_totals(self):
        graph = m._counts(m._state([row(0, "ABCDABCDABCD")]))
        null = m._shuffle(graph)
        self.assertNotEqual(null, graph)
        self.assertEqual(null, m._shuffle(graph))
        for i in (0, 1):
            self.assertEqual(Counter(e[i] for e in graph.elements()), Counter(e[i] for e in null.elements()))

    def test_graph_fits_are_paired_and_blind_to_hidden_answers(self):
        rows, first = self.evaluate("P112", fixture())
        changed, second = self.evaluate("P112", fixture("Q"))
        self.assertEqual(first["models"], second["models"])
        self.assertEqual(len({(r["eval_sha256"], r["n"]) for r in rows}), 1)
        self.assertNotEqual(rows[0]["eval_sha256"], changed[0]["eval_sha256"])
        for name in m.ENCODERS:
            fit = first["models"][name]
            self.assertLess(fit["loss"], fit["initial_loss"])
            self.assertNotIn("Y", fit["vocabulary"])
            self.assertIn("shuffled_" + name, first["models"])
        self.assertGreater(first["models"]["node2vec"]["targets"], first["models"]["rgcn"]["targets"])
        panel = first["panels"]["next"]
        self.assertEqual(panel["scores"]["gat"]["unseen_targets"], 2)
        self.assertEqual(panel["unseen_pairs"]["queries"], 2)
        self.assertEqual((rows, first), self.evaluate("P112", fixture()))

    def test_all_arms_share_the_same_test_cases_and_controls(self):
        with patch.object(m, "STEPS", 2):
            for phase in ("P112", "P114"):
                identities = []
                for arm in m.ARMS:
                    rows, _ = self.evaluate(phase, fixture(), arm)
                    identities.append([(r["dataset"], r["method"], r["eval_sha256"], r["n"], r.get("control")) for r in rows])
                self.assertTrue(all(identity == identities[0] for identity in identities))

    def test_pinned_memory_and_exposure(self):
        rows, first = self.evaluate("P114", fixture())
        path, digest = self.stage / first["memory"], first["sha256"]
        old, new = m.load_memory(path, digest, "linear-a", "full")
        self.assertFalse(set(old["groups"]) & set(new["groups"]))
        self.assertNotIn("linear-a:T 20", old["groups"])
        self.assertNotIn("linear-a:T 21", new["groups"])
        self.assertEqual(first["replay_edges"], 4)
        self.assertEqual(first["models"]["cumulative"]["occurrences"], first["models"]["fresh"]["occurrences"] + 40)
        for side, baseline in (("earlier", "frozen"), ("later", "fresh")):
            panel = first["panels"][side]
            self.assertIn("cumulative_minus_shuffled", panel["contrasts"])
            self.assertEqual(next(r["control"] for r in rows if r["dataset"].endswith(side)
                                  and r["method"] == "cumulative"), baseline)
        _, second = self.evaluate("P114", fixture("Q"))
        self.assertEqual((first["models"], digest), (second["models"], second["sha256"]))
        with self.assertRaises(ValueError):
            m.load_memory(path, digest, "linear-a", "selected-17")
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            m.load_memory(path, digest, "linear-a", "full")

    def test_sparse_and_degenerate_controls(self):
        data = {"linear-a": [row(0, "ABC"), row(1, "ABD"), row(2, "DE", "other"), row(3, "DF", "other"),
                             row(4, "AB", split="validation"), row(5, "D", "other", "validation"),
                             row(6, "AB", None, "validation")]}
        rows, info = self.evaluate("P114", data)
        self.assertEqual(info["excluded_validation"], ["linear-a:T 6"])
        self.assertTrue(all(r["value"] is None for r in rows if r["dataset"].endswith("later")))
        self.assertEqual(list(info["panels"]["earlier"]["blocked"]), ["shuffled"])
        self.assertNotIn("cumulative_minus_shuffled", info["panels"]["earlier"]["contrasts"])
        rows, _ = self.evaluate("P112", {"linear-a": [row(0, "A"), row(1, "B"), row(2, "C", split="validation")]})
        self.assertTrue(all(r["status"] == "BLOCKED_DATA" and r["value"] is None for r in rows))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_forward_and_backward(self):
        for name in m.ENCODERS:
            model = m._Predictor(name, torch.eye(4, device="cuda"))
            model().sum().backward()
            self.assertTrue(all(p.grad is not None and p.grad.is_cuda for p in model.parameters()))
