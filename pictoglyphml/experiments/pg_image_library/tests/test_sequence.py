from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pictoglyphml.experiments.pg_image_library import sequence as study


def panel():
    return [dict(group=f"g{i}", corpus="linear-a", split="train" if i < 64 else "validation",
                 sequences=[["A", "B" if i < 64 else "?", "C"], ["A", "B"]]) for i in range(66)]


class SequenceTests(unittest.TestCase):
    def test_boundaries_and_hidden_occurrences(self):
        rows = panel()
        parts = study.features.partition(rows)
        data = study._data(parts, "full")["linear-a"]
        self.assertEqual(data["tokens"], ["A", "B", "C"])
        x, y = data["validation"]
        self.assertEqual(y.tolist(), [-1, -1])
        self.assertEqual(x.tolist(), [[-2, -2, -2, 0, 2, -2, -2, -2]] * 2)
        rows[-1]["sequences"][0][1] = "A"
        new = study._data(study.features.partition(rows), "full")["linear-a"]
        self.assertTrue(torch.equal(new["validation"][0], x))
        self.assertEqual(new["validation"][1].tolist(), [-1, 0])
        for name, scores in study._controls(new).items():
            np.testing.assert_array_equal(scores, study._controls(data)[name])
        self.assertEqual(len(data["train"][1]), 64)
        selected = study._data(parts, "selected")["linear-a"]
        self.assertTrue(torch.equal(selected["validation"][0], x))
        self.assertLess(selected["groups"], data["groups"])

    def test_answer_does_not_enter_forward_or_reverse_state(self):
        vocab = {"linear-a": ["A", "B", "C"]}
        x = torch.tensor([[0, 1, 0, 1, 0, 0, 0, 0], [0, 1, 0, 1, 2, 1, 2, 1]])
        torch.manual_seed(91)
        gru = study.SequenceModel(vocab, False)
        bigru = study.SequenceModel(vocab, True)
        causal = gru("linear-a", x)
        bidirectional = bigru("linear-a", x)
        torch.testing.assert_close(causal[0], causal[1])
        self.assertFalse(torch.allclose(bidirectional[0], bidirectional[1]))

    def test_cross_version_leakage_and_test_rejected(self):
        with self.assertRaises(ValueError):
            study.features.partition([dict(corpus="rosetta-H", group="h:section-1", split="train", sequences=[["A"]]),
                                      dict(corpus="rosetta-G", group="g:section-1", split="validation", sequences=[["B"]])])
        rows = panel()
        rows[-1]["split"] = "test"
        with self.assertRaises(ValueError):
            study.features.partition(rows)

    def test_ties_and_unknowns_stay_in_denominator(self):
        scores = np.array([[.2, .4, .4], [.2, .4, .4]])
        y = np.array([1, -1])
        self.assertAlmostEqual(study._score(scores, y, 1), .25)
        self.assertAlmostEqual(study._score(scores, y, 3), .5)

    def test_outputs_input_pin_and_saved_inference(self):
        with TemporaryDirectory() as folder, patch.object(study.sources, "from_cache", return_value=(panel(), {"rows_sha256": "ok"})):
            dest = Path(folder)
            with self.assertRaisesRegex(ValueError, "identity"):
                study.run(dest, dest, "cpu", expected="changed")
            with patch("builtins.print"):
                report = study.run(dest, dest, "cpu", expected="ok")
            self.assertEqual({p.name for p in dest.iterdir()}, {"summary.json", "summary.csv", "model.pt"})
            self.assertEqual(len(report["rows"]), 20)
            for row in report["rows"]:
                self.assertEqual((row["unsupported"], row["n"], row["top1"]), (2, 2, 0.))
            for right, method in [(["C"], "bigru"), ([], "gru")]:
                result = study.predict(dest / "model.pt", "linear-a", ["x", "A"], right)
                self.assertEqual(result["method"], method)
                self.assertEqual(result["unknown"], ["x"])
                self.assertEqual(set(v["token"] for v in result["candidates"]), {"A", "B", "C"})
            with self.assertRaisesRegex(ValueError, "empty"):
                study.run(dest, dest, "cpu")
