import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pictoglyphml.experiments.pg_context_learning import attribution as a


def example(i, split, year, region):
    return dict(group=str(i), split=split, tokens=list("ABC"), sequences=[list("AB"), ["C"]], ordered=True,
                material="bronze", date_min=year, date_max=year, region=region)


class AttributionTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(a._interval(dict(date_min=-1, date_max=1)), (0, 1))
        self.assertIsNone(a._interval(dict(date_min=0, date_max=1)))
        self.assertEqual(a._year(0), -1)
        self.assertNotIn("BC", list(a._grams(["AB", "C"])))
        self.assertEqual(a._at_k(np.ones(4), 2, 3), .75)
        self.assertEqual(a._at_k(np.ones(4), -1, 3), 0.)

    def test_material_never_encodes_free_text_locality(self):
        a1 = example(1, "train", 33, "Taormina")
        a2 = dict(a1, material="limestone")
        b = dict(a1, material="grey limestone, likely calcare di Taormina")
        c = dict(a1, material="Taormina")
        _, features = a._features([a1, a2], [b, c])
        np.testing.assert_array_equal(features[1], features[2])
        self.assertFalse(features[3].any())
        self.assertEqual(a._material(dict(a1, material="pietra di Selinunte")), "stone")

    def test_disjoint_and_blocked(self):
        x = example(0, "train", None, "")
        with self.assertRaises(ValueError):
            a.run("t", [x], [dict(x, split="validation")], "cpu", None)
        with self.assertRaises(ValueError):
            a.run("t", [x], [dict(x, split="test", group="1")], "cpu", None)
        rows = a.run("t", [x], [dict(x, split="validation", group="1")], "cpu", None)
        self.assertTrue(all(r["status"] == "BLOCKED_DATA" and r["value"] is None for r in rows))

    def test_new_place_counts_and_hidden_targets_cannot_affect_predictions(self):
        train = [example(i, "train", i+1, "AB"[i%2]) for i in range(6)]
        test = [example(9, "validation", -500, "C"), example(8, "validation", 200, "B")]
        def check(rows):
            with tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                results = a.run("t", train, rows, "cpu", out)
                self.assertEqual(len(results), 36)
                self.assertTrue(all(r["unsupported"] == 1 for r in results if r["metric"] == "top1"))
                details = [json.loads(s) for s in (out / "t-attribution.jsonl").read_text().splitlines()]
                return [(r.get("predicted_year"), r.get("leading_labels")) for r in details]
        self.assertEqual(check(test), check([dict(r, date_max=800, region="D" if i == 0 else "A") for i,r in enumerate(test)]))
