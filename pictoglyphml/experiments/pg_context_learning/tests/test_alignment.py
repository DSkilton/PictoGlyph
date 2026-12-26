"""P31 controls, held-out passage identities, and a small PyTorch replay."""

import csv
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_canopus_transfer import sources
from pictoglyphml.experiments.pg_context_learning import alignment
from pictoglyphml.experiments.pg_rosetta_research.corpus import Corpus


def fixture():
    texts = {lang: {i: (i,) * 4 for i in range(46)} for lang in "DG"}
    forms = {"D": {i: f"d{i}" for i in range(46)}, "G": {i: "α" + chr(97+i//26) + chr(97+i%26) for i in range(46)}}
    clauses = [sources.Clause(str(i), "topic", (forms["D"][i],) * (4 if i == 0 else 1),
                              {"kom": (forms["G"][i],)}, {}) for i in range(40)]
    return Corpus(texts, {}, forms, {}), clauses


class AlignmentTests(unittest.TestCase):
    def test_vocabulary_and_idf_are_fitted_on_selected_training_only(self):
        training, _ = fixture()
        train, encode = alignment._features(training, (0, 1), "D")
        matrix, coverage = encode([("d0",), ("d2",)])
        np.testing.assert_array_equal(matrix[0], train[0])
        np.testing.assert_array_equal(matrix[1], [0, 0])
        self.assertEqual(coverage, {"tokens": 2, "mapped": 1, "unsupported_passages": 1})

    def test_panel_and_arm_checks_before_fitting(self):
        training, clauses = fixture()
        for panel, arm in ((clauses, "selected-4"), (clauses[:-1], "full"),
                           ([clauses[1], *clauses[1:]], "full"), ([replace(clauses[0], demotic=()), *clauses[1:]], "full")):
            with self.assertRaises(ValueError):
                alignment.run(training, panel, arm, "cpu", None)

    def test_low_overlap_keeps_the_full_target_pool_and_ties(self):
        queries = list("abcd")
        overlap = {q: {"D": 4 if q == "a" else 1, "G": 0} for q in queries}
        rows, details = alignment._score("DG", queries, queries[::-1], {"chance": np.zeros((4, 4))}, overlap, "fixture", 46)
        self.assertEqual([r["n"] for r in rows], [4, 4, 4, 3, 3, 3])
        self.assertEqual([r["value"] for r in rows if r["metric"] == "top1"], [.25, .25])
        self.assertEqual([r["value"] for r in rows if r["metric"] == "top3"], [.75, .75])
        self.assertTrue(all(r["first_choices"] == "a b c d" and r["last"] == 4 for r in details))

    @unittest.skipUnless(find_spec("torch"), "PyTorch required for P31 training")
    def test_paired_replay_and_no_editorial_links_in_model(self):
        import torch

        training, clauses = fixture()
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, original_threads)
        torch.set_num_threads(1)

        def execute(data, panel, arm):
            with TemporaryDirectory() as temp, patch.object(alignment, "EPOCHS", 8):
                path = Path(temp)
                rows = alignment.run(data, panel, arm, "cpu", path)
                manifest = json.loads((path / "alignment.json").read_text())
                with (path / "passages.csv").open() as stream:
                    details = list(csv.DictReader(stream))
                return rows, manifest, details

        full = execute(training, clauses, "full")
        hidden = [replace(c, topic="edited", evidence={"answer": i}) for i, c in enumerate(reversed(clauses))]
        self.assertEqual(full, execute(replace(training, gold={("D", "G", 0): {0: {999}}}), hidden, "full"))
        selected = execute(training, clauses, "selected-17")
        for result, n in ((selected, 23), (full, 46)):
            rows, info, details = result
            self.assertEqual({r["train_n"] for r in rows}, {n})
            self.assertEqual(len(details), 40 * 2 * 9)
            self.assertCountEqual(info["sections"], info["deranged_targets"])
            self.assertTrue(all(a != b for a, b in zip(info["sections"], info["deranged_targets"])))
            self.assertLess(info["paired"]["final_loss"], info["paired"]["initial_loss"])
            self.assertNotEqual(info["paired"]["weights_sha256"], info["deranged"]["weights_sha256"])
        self.assertLess(set(selected[1]["sections"]), set(full[1]["sections"]))
        self.assertEqual([r["eval_sha256"] for r in selected[0]], [r["eval_sha256"] for r in full[0]])
        self.assertEqual({r["value"] for r in full[0] if r["method"] == "combined" and r["metric"] == "top1"}, {1.0})
