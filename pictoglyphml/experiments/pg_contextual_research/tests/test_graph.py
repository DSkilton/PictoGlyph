import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pictoglyphml.experiments.pg_contextual_research.graph import run


def corpus():
    return [dict(group=f"g{i:02d}", split="train" if i < 12 else "validation", script="Greek",
                 date_min=100 + i % 2 * 100, date_max=130 + i % 2 * 100, date_basis="inscription_date",
                 region="A" if i % 2 else "B", tokens=list("aabbc" if i % 2 else "deffg"),
                 source="fixture", ordered=False) for i in range(18)]


class GraphTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def evaluate(self, rows):
        result = run(rows, self.out, 17)
        json.dumps(result, allow_nan=False)
        return result

    def predictions(self):
        return [json.loads(line) for line in (self.out / "graph-predictions.jsonl").read_text().splitlines()]

    def test_training_edges_and_holdout(self):
        rows = corpus()
        result = self.evaluate(rows)
        self.assertEqual(result["P6"]["status"], "COMPLETE")
        self.assertEqual(result["P7"]["status"], "COMPLETE")
        links = result["P6"]["tasks"][0]
        self.assertGreater(links["model"], links["prior"])
        self.assertEqual(links["queries"], 21)
        date, region = result["P7"]["tasks"]
        self.assertEqual(date["model"], 0.)
        self.assertEqual(region["model"], 1.)
        self.assertGreater(region["gain_vs_prior"], 0.)
        self.assertEqual(region["supported_validation"], 6)
        training = {r["group"] for r in rows[:12]}
        edges = (self.out / "graph-links.jsonl").read_text().splitlines()
        self.assertEqual(training, {json.loads(line)["group"] for line in edges})
        for row in self.predictions():
            self.assertNotIn(row["group"], training)
            self.assertTrue(set(row.get("references", [])) <= training)

    def test_validation_metadata_does_not_fit_or_predict(self):
        rows = corpus()
        self.evaluate(rows)
        with np.load(self.out / "graph-0.npz", allow_pickle=False) as params:
            model = dict(params)
        predictions = [r["prediction"] for r in self.predictions()]
        for r in rows[12:]:
            r.update(region="new", date_min=-2000, date_max=-1800, source="source-change")
        shifted = self.evaluate(rows)
        self.assertEqual(shifted["P7"]["tasks"][1]["supported_validation"], 0)
        self.assertEqual(predictions, [r["prediction"] for r in self.predictions()])
        with np.load(self.out / "graph-0.npz", allow_pickle=False) as params:
            for key, value in model.items():
                np.testing.assert_array_equal(value, params[key])

    def test_missing_context_and_unseen_types(self):
        rows = corpus()
        for r in rows:
            r.update(date_basis="", region="")
        for r in rows[12:]:
            r["tokens"] += ["held-out-only"]
        result = self.evaluate(rows)
        self.assertEqual(result["P7"]["status"], "BLOCKED_DATA")
        task = result["P6"]["tasks"][0]
        self.assertEqual(task["queries"] - task["supported_queries"], 6)
        self.assertEqual([r["expected_rr"] for r in self.predictions() if r["truth"] == "held-out-only"], [0.] * 6)

    def test_incompatible_bases_and_scripts_stay_separate(self):
        rows = corpus()
        for r in rows[12:]:
            r["date_basis"] = "copy_date"
        result = self.evaluate(rows)
        self.assertEqual(result["P7"]["status"], "PARTIAL")
        self.assertEqual(result["P7"]["completed"], 1)
        for r in rows[12:]:
            r["script"] = "Other"
        self.assertEqual(self.evaluate(rows)["P6"]["status"], "BLOCKED_DATA")

    def test_single_possible_answer_is_not_a_win(self):
        rows = corpus()
        for r in rows[12:]:
            r["tokens"] = list("abcdefg")
        result = self.evaluate(rows)
        self.assertEqual(result["P6"]["status"], "BLOCKED_DATA")
        self.assertEqual(result["P6"]["tasks"][0]["groups_without_alternatives"], 6)

    def test_reject_reserved_or_reused_group(self):
        rows = corpus()
        rows[-1]["split"] = "test"
        with self.assertRaises(ValueError):
            self.evaluate(rows)
        rows[-1].update(split="validation", group=rows[0]["group"])
        with self.assertRaises(ValueError):
            self.evaluate(rows)
