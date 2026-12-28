from collections import Counter
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from pictoglyphml.experiments.pg_graph_research import profiles as p


def panel(name, train="ABBC", held="ABBC"):
    return [dict(group=f"{name}:{i}", split="train" if i < 12 else "validation",
                 sequences=[list(train if i < 12 else held), [str(i)]], site="ignore", motif="ignore")
            for i in range(16)]


def parallel():
    texts = {"H": {k: (k % 2, 2, 100+k) for k in range(12)},
             "D": {k: (1-k % 2, 2, 100+k) for k in range(12)}}
    gold = {("H", "D", k): {0: {0}, 2: {1, 2}} for k in range(12)}
    return texts, gold


class RoleTests(unittest.TestCase):
    def test_run_boundaries_and_distinct_parent_support(self):
        rows = [dict(sequences=[list("AAB"), ["A"]]) for _ in range(3)]
        rows[0]["sequences"].extend([["C"]]*10)
        info = p._roles(rows, "cpu")
        self.assertEqual(info.labels, ("A", "B"))
        self.assertEqual(info.parents, [3, 3])
        self.assertEqual(info.counts, [9, 3])
        self.assertEqual(info.features[0].tolist(), [2/3, 1/3, 2/3, 2/3, 1/3, 2/6])
        self.assertEqual(info.features[1].tolist(), [0, 1, 0, 0, 1/3, 0])

    def test_nearest_ties_and_exact_shuffle_within_frequency_bands(self):
        roles = p._roles([dict(sequences=[list("ABC"), list("XBC")])] * 3, "cpu")
        _, choices, control = p._nominations(roles, roles)
        self.assertEqual(choices[0].tolist(), [.5, 0, 0, .5])
        self.assertEqual(choices[1].tolist(), [0, 1, 0, 0])
        self.assertEqual(control[1].tolist(), [0, .5, .5, 0])
        ranks = p._percentiles(torch.tensor([[.7, .7, .6]], dtype=torch.float64))
        self.assertEqual(ranks.tolist(), [[.75, .75, 0.]])

    def test_no_spelling_or_metadata_shortcut_and_neutral_abstentions(self):
        def match(train, held):
            data = {"linear-a": panel("linear-a"), "indus": panel("indus", train, held)}
            panels = {name: p._panel(data, name, "full", "cpu") for name in data}
            return p._pair("linear-a", "indus", panels)

        rows, audit = match("CBBA", "CBBA")
        self.assertEqual(rows[0]["value"], 1)
        self.assertEqual(audit["top"]["held_support"], [4, 4])
        self.assertNotEqual(audit["top"]["left_sign"], audit["top"]["right_sign"])
        self.assertEqual(rows[0]["value"], match("XYYZ", "XYYZ")[0][0]["value"])
        missing, audit = match("XYYZ", "QRST")
        self.assertEqual([r["value"] for r in missing], [.5, .5])
        self.assertEqual(audit["profile"]["covered_weight"], 0)
        self.assertIsNone(audit["top"])
        sparse, _ = match("A", "BC")
        self.assertTrue(all(r["status"] == "BLOCKED_DATA" and r["value"] is None for r in sparse))

    def test_pairing_across_arms_and_parent_leakage(self):
        data = {k: panel(k) for k in p.SCRIPTS}
        with tempfile.TemporaryDirectory() as folder:
            first = p.run("P108", data, "selected-17", "cpu", Path(folder))
            full = p.run("P108", data, "full", "cpu", Path(folder))
            audit = json.loads((Path(folder)/"p108.json").read_text())
        self.assertEqual(len(audit["pairs"]), 15)
        self.assertEqual(len(full), 30)
        self.assertEqual([(r["n"], r["eval_sha256"]) for r in first], [(r["n"], r["eval_sha256"]) for r in full])
        for bad in (dict(group="linear-a:0"), dict(split="test"), dict(group="indus:3")):
            records = panel("linear-a")
            records[-1].update(bad)
            with self.assertRaises(ValueError):
                p._panel({"linear-a": records}, "linear-a", "full", "cpu")


class RosettaTests(unittest.TestCase):
    def test_local_codes_unseen_words_and_shuffled_graph(self):
        x = {1: (0,), 2: (1,), 3: (2,)}
        y = {1: (1,), 2: (0,), 3: (2,)}
        predict, left, right = p._graphs(x, y, [1, 2], "cpu")
        self.assertNotIn(2, left)
        self.assertNotIn(2, right)
        values = predict((0, 2), (0, 1, 2))
        self.assertEqual(values["graph"].tolist(), [[-.5, .5, 0], [0, 0, 0]])
        self.assertEqual(len(values["shuffled"]), 1)
        self.assertTrue(torch.allclose(values["shuffled"][0], values["position_frequency"] - values["graph"]))
        renamed = {k: tuple(str(i+5) for i in v) for k, v in y.items()}
        other, _, _ = p._graphs(x, renamed, [1, 2], "cpu")
        for key, matrix in other((0, 2), ("5", "6", "7")).items():
            self.assertTrue(torch.equal(matrix, values[key]))

    def test_many_to_many_ties_unlinked_and_out_of_bounds(self):
        matrix = torch.tensor([[1., 1., 1.], [0., 1., 2.], [1., 0., 0.]])
        scores = dict(combined=matrix, shuffled=torch.stack([matrix, matrix.flip(1)]))
        values = p._section(scores, {0: {0, 2}, 1: {2}}, "cpu")
        self.assertAlmostEqual(values["combined"], 2/3 + 1)
        self.assertAlmostEqual(values["shuffled"], 2/3 + .5)
        self.assertAlmostEqual(values["chance"], 1)
        for links in ({0: {-1}}, {3: {0}}, {0: set()}):
            with self.assertRaises(ValueError):
                p._section(scores, links, "cpu")

    def test_review_uses_a_positive_graph_change_before_revealing_labels(self):
        base = torch.tensor([[1., 0.], [1., 0.]])
        graph = torch.tensor([[0., 2.], [-4., 0.]])
        scores = dict(combined=base + graph, graph=graph, position=base, position_frequency=base)
        counts = [Counter([1, 1]), Counter([4, 4, 4])]
        top = p._nomination(scores, 9, (1, 2), (3, 4), counts)
        self.assertEqual((top["source_index"], top["target_index"], top["train_support"]), (0, 1, [2, 3]))
        self.assertNotIn("credit", top)
        texts = {"H": {9: (1, 2)}, "D": {9: (3, 4)}}
        forms = {"H": {1: "left"}, "D": {4: "right"}}
        corpus = p.corpus.Corpus(texts, {}, forms, {})
        p._review(top, corpus, "HD")
        self.assertIsNone(top["credit"])
        self.assertEqual(top["target_uid"], "word:rosetta:D:" + p.fingerprint(["right"])[:24])
        corpus.gold["H", "D", 9] = {0: {1}}
        p._review(top, corpus, "HD")
        self.assertEqual((top["credit"], top["position_credit"]), (1, 0))
        self.assertIsNone(p._nomination(dict(scores, combined=base), 9, (1, 2), (3, 4), counts))

    def test_fold_pairing_no_reverse_or_pivot_links(self):
        texts, gold = parallel()
        original, audit = p._links(texts, gold, "HD", "full", "cpu")
        gold.update({("D", "H", 1): {0: {99}}, ("H", "G", 1): {0: {99}}})
        texts["G"] = {1: (99,)}
        repeat, _ = p._links(texts, gold, "HD", "full", "cpu")
        self.assertEqual(original, repeat)
        self.assertEqual((audit["eligible"], audit["linked"], audit["seen_source"]), (36, 24, 12))
        self.assertEqual(audit["seen_positive"], 24)
        self.assertEqual(sorted(k for fold in audit["folds"] for k in fold["held"]), list(range(12)))
        selected, part = p._links(texts, gold, "HD", "selected-42", "cpu")
        for a, b in zip(audit["folds"], part["folds"], strict=True):
            self.assertEqual(a["held"], b["held"])
            self.assertTrue(set(a["train"]).isdisjoint(a["held"]))
            self.assertTrue(set(b["train"]) < set(a["train"]))
        self.assertEqual({r["eval_sha256"] for r in original}, {r["eval_sha256"] for r in selected})
        self.assertTrue(all(r["n"] == 24 for r in original))
        with patch.object(p.align, "partition", return_value=([0, 1], [1, 2])):
            with self.assertRaises(ValueError):
                p._links(texts, gold, "HD", "full", "cpu")
