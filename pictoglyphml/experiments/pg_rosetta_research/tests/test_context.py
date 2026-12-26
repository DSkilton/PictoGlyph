import json
import unittest
from unittest.mock import patch

from pictoglyphml.experiments.pg_rosetta_research import context
from pictoglyphml.experiments.pg_translation_keys.graph import load_catalogue


class ContextTests(unittest.TestCase):
    def test_reference_units_and_coverage(self):
        result = context.run()
        json.dumps(result, allow_nan=False)
        self.assertEqual((result["n_witnesses"], result["n_comparisons_excluded"]), (8, 2))
        witnesses = {w["id"]: w for w in result["witnesses"]}
        self.assertNotIn("pyrgi", witnesses)
        self.assertNotIn("xian", witnesses)
        self.assertIn("summary", witnesses["letoon"]["roles"])
        self.assertEqual(len(witnesses["rosetta-bm"]["languages"]), 2)
        self.assertEqual(len(witnesses["rosetta-bm"]["scripts"]), 3)
        self.assertIsNone(witnesses["k-3118"]["features"]["place"])
        self.assertIsNone(witnesses["karatepe"]["features"]["date"])
        self.assertTrue(all(w["sources"] for w in witnesses.values()))
        self.assertEqual({r["feature"]: r["n_queries"] for r in result["results"]},
                         {"place": 7, "date": 6, "genre": 8, "combined": 6})

    def test_uncertain_dates_tie_and_calendar_has_no_zero(self):
        self.assertEqual(context._distance((-1, -1), (1, 1)), (1, 1))
        self.assertEqual(context._distance((-196, -196), (-200, -101)), (0, 95))
        self.assertEqual(context._date_range("Late 6th century BCE"), (-600, -501))
        data = context.run()["rosetta"]
        self.assertEqual(data["date"]["all"]["neighbours"], ["canopus", "cippi-malta"])
        self.assertAlmostEqual(data["date"]["all"]["language"]["similarity"], (1 + 1 / 3) / 2)

    def test_leave_one_out_and_exclude_same_series_from_both_arms(self):
        result = context.run()
        for arms in result["queries"].values():
            for branch in arms.values():
                for row in branch:
                    self.assertNotIn(row["id"], row["neighbours"])
        query = result["rosetta"]["combined"]
        self.assertEqual(query["all"]["neighbours"], ["canopus"])
        reduced = query["without_same_series"]
        self.assertEqual(reduced["neighbours"], ["cippi-malta", "letoon", "psalter-158-2"])
        self.assertEqual(reduced["n_candidates"], 4)
        self.assertAlmostEqual(reduced["language"]["random_baseline"], (1 / 3 + 1 / 4) / 4)
        self.assertAlmostEqual(reduced["language"]["similarity"], (1 / 3 + 1 / 4) / 3)

    def test_targets_and_notes_cannot_select_neighbours(self):
        original = context.run()
        altered = load_catalogue()
        for item in altered["artefacts"]:
            if item["id"] == "rosetta-bm":
                del item["note"]
                for v in item["versions"]:
                    v.update(script="phoenician", language="phoenician")
        with patch.object(context, "load_catalogue", return_value=altered):
            updated = context.run()
        for feature, arms in original["queries"].items():
            for name, rows in arms.items():
                self.assertEqual([r["neighbours"] for r in rows],
                                 [r["neighbours"] for r in updated["queries"][feature][name]])
        self.assertNotEqual(original["results"], updated["results"])
