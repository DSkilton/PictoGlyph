import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.experiments.pg_canopus_transfer import diagnostics, evaluate, study


class DiagnosticsTests(unittest.TestCase):
    def test_boundaries_and_tied_fragments(self):
        self.assertEqual(diagnostics.longest("abcd", {1: "ab|cd", 2: "cd"}), (2, {"ab": [1], "cd": [1, 2]}))
        self.assertEqual(diagnostics.longest("abcd", {1: "ab", 2: "cd"}), (2, {"ab": [1], "cd": [2]}))
        self.assertEqual(diagnostics.longest("a", {1: "b"}), (0, {}))

    def test_slice_uses_original_credit(self):
        overlap = {"A": {"G": 4, "D": 1}, "B": {"G": 1, "D": 3}}
        rows = [{"id": key, "arm": "full", "direction": d, "cohort": "kom-all", "method": m, "top1": score}
                for key, score in (("A", 0.5), ("B", 0.0)) for d in ("DG", "GD")
                for m in ("length", "combined", "linked")]
        sliced = diagnostics.sensitivity(overlap, rows)
        self.assertEqual([r["combined"] for r in sliced], [0, 0.5, 0, 0.5])
        self.assertTrue(all(r["n"] == 1 for r in sliced))

    def test_refuse_overwrite_before_reading_any_input(self):
        with tempfile.TemporaryDirectory() as root, patch.object(study.sources, "rosetta") as loader:
            with self.assertRaises(FileExistsError):
                study.run("a", "b", root, True)
            with self.assertRaises(FileExistsError):
                study.run("a", Path(root)/"cache", Path(root)/"cache", True)
            loader.assert_not_called()

    def test_unknown_cohort(self):
        with self.assertRaises(ValueError):
            evaluate.evaluate(None, [], "custom")

    @unittest.skipUnless(os.environ.get("PG_ROSETTA_DATA") and os.environ.get("PG_CANOPUS_DATA"),
                         "Set both cache paths for the end-to-end study")
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.urlopen", side_effect=AssertionError):
            root = Path(tmp)/"results"
            stats = study.run(os.environ["PG_ROSETTA_DATA"], os.environ["PG_CANOPUS_DATA"], root, offline=True)
            self.assertFalse(stats["reserved_test_evaluated"])
            self.assertFalse(stats["gpu_queue_used"])
            self.assertEqual(stats["n_matched"], 39)
            self.assertEqual(stats["n_identical"], 31)
            self.assertEqual(len(json.loads((root/"training.json").read_text())["models"]), 8)
            self.assertEqual([r["n"] for r in stats["runs"]], [33, 7, 33, 7])
            self.assertEqual([r["longest"] for r in stats["signs"]], [4, 8, 2, 3, 2])
            self.assertIn("Canopus", (root/"index.html").read_text(encoding="utf-8"))
            with (root/"summary.csv").open(encoding="utf-8", newline="") as f:
                results = list(csv.DictReader(f))
            self.assertEqual([r["direction"] for r in results], ["DG", "GD"])
            for r, expected in zip(results, [0.2375, 0.20833333333333334]):
                self.assertAlmostEqual(float(r["full"]), expected)
                self.assertEqual(len(stats["controls"][r["direction"]]["shuffles"]), 99)
