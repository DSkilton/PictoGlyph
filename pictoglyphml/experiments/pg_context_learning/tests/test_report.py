import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pictoglyphml.experiments.pg_context_learning.report import write


class ReportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.plan = dict(phases=["P31"], arms=["selected-17", "selected-42", "selected-73", "full"],
                         device="cuda", public_only=False)
        self.results = {}
        for arm, score in zip(self.plan["arms"], [.1, .2, .3, .4], strict=True):
            row = dict(dataset="canopus-DG", method="neural", metric="top1", value=score, n=40,
                       train_n=46 if arm == "full" else 23, eval_sha256="a"*64, supported=30)
            self.results["P31-" + arm] = dict(phase="P31", arm=arm, rows=[row], worker={"name": "GPU"})

    def read(self, filename="summary.csv"):
        with (self.output / filename).open() as stream:
            return list(csv.DictReader(stream))

    def test_paired_summary_and_extras(self):
        folder = self.output / "P31-full"
        folder.mkdir()
        (folder / "passages.csv").touch()
        write(self.output, self.plan, self.results)
        row, = self.read()
        self.assertEqual(row["status"], "COMPLETE")
        for field, value in zip(("selected_mean", "selected_sd", "full", "full_minus_selected"), (.2, .1, .4, .2)):
            self.assertAlmostEqual(float(row[field]), value)
        self.assertEqual(self.read("arms.csv")[-1]["supported"], "30")
        self.assertIn("P31-full/passages.csv", (self.output / "index.html").read_text())

    def test_empty_partial_and_blocked(self):
        write(self.output, self.plan, {})
        self.assertEqual(self.read(), [])
        self.results.pop("P31-selected-73")
        write(self.output, self.plan, self.results)
        self.assertEqual(self.read()[0]["selected_mean"], "")
        self.assertEqual(self.read()[0]["status"], "PENDING")
        self.results["P31-full"]["rows"][0].update(status="BLOCKED_DATA", reason="<missing>", value=None)
        write(self.output, self.plan, self.results)
        self.assertEqual(self.read()[0]["status"], "BLOCKED_DATA")
        self.assertIn("&lt;missing&gt;", (self.output / "index.html").read_text())
        progress = json.loads((self.output / "progress.json").read_text())
        self.assertEqual(progress["completed"], 3)
        self.assertEqual(progress["workers"]["P31-full"]["name"], "GPU")
        self.assertFalse(progress["reserved_test_evaluated"])

    def test_unpaired_and_duplicate_guards(self):
        rows = self.results["P31-full"]["rows"]
        for field, value in (("n", 10), ("eval_sha256", "b"*64)):
            original = rows[0][field]
            rows[0][field] = value
            write(self.output, self.plan, self.results)
            row, = self.read()
            self.assertEqual(row["status"], "UNPAIRED")
            self.assertEqual(row["full_minus_selected"], "")
            rows[0][field] = original
        rows.append(rows[0])
        with self.assertRaises(ValueError):
            write(self.output, self.plan, self.results)
        self.assertEqual(self.read()[0]["status"], "UNPAIRED")
