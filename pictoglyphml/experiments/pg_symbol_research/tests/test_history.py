import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_symbol_research import history


def record(key, first, last, tokens="αβ", split="train"):
    return dict(group=key, ids=[key], language="grc", date_basis="origDate", date_min=first, date_max=last,
                tokens=list(tokens), split=split, region=key)


class HistoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.stage = Path(folder.name)
        self.train = [record("a", -150, -150, "αα"), record("b", -1, -1, "ββ"), record("c", -1, 1, "γγ")]
        self.val = [record("q", 1, 5, "ββ", "validation"), record("z", 1, 5, "ωω", "validation")]
        self.data = {"sicily-greek": self.train + self.val}

    def test_no_year_zero_or_overlap_and_no_held_vote(self):
        training = self.train + [record("x", 0, 1), record("y", 25, 25)]
        t, v = history._cohorts({"sicily-greek": training + self.val}, "full")
        self.assertEqual(len(t), 4)
        idx, _, support, evidence = history._temporal(v[0], t)
        self.assertEqual([t[i]["group"] for i in idx], ["a", "b"])
        self.assertTrue(support)
        self.assertEqual(evidence["closest_lag_years"], 1)
        self.data["sicily-greek"] = training + self.val
        def forecast():
            rows = history.p43(self.data, "full", "cpu", self.stage)
            audit = [json.loads(s) for s in (self.stage / "sicily-greek-time.jsonl").read_text().splitlines()]
            return rows[0], audit
        row, details = forecast()
        self.assertAlmostEqual(row["value"], .25)
        self.assertEqual(details[1]["methods"]["recent_past"]["overlap"], 0)
        before = details[0]["methods"]["recent_past"]["predicted"]
        self.assertGreater(before["β"], before["α"])
        self.assertEqual(set(before), {"α", "β"})
        self.val[0]["tokens"] = ["α"]
        training[-1]["tokens"] = ["δ"]
        _, changed = forecast()
        self.assertEqual(before, changed[0]["methods"]["recent_past"]["predicted"])

    def test_unsupported_stays_in_all_arms(self):
        self.data["sicily-greek"].append(record("first", -500, -490, split="validation"))
        full = history.p43(self.data, "full", "cpu", self.stage)[0]
        small = history.p43(self.data, "selected-17", "cpu", self.stage)[0]
        self.assertEqual(small["status"], "BLOCKED_DATA")
        self.assertEqual(small["eval_sha256"], full["eval_sha256"])
        self.assertEqual(full["abstentions"], 1)
        self.assertEqual(full["n"], 3)
        self.assertAlmostEqual(full["value"], 1/6)

    def test_reject_shared_groups_editions_and_test(self):
        for changes in [dict(split="test"), dict(group="q"), dict(ids=["z"]), dict(language="lat")]:
            data = {"sicily-greek": self.train + self.val + [record("new", 1, 1) | changes]}
            with self.assertRaises(ValueError):
                history.p43(data, "full", "cpu", self.stage)

    def test_other_places_and_time_overlap_equal_weight_per_site(self):
        points = {"q": (0, 0), "a": (0, 1), "b": (0, 1), "c": (0, 2), "d": (0, 0), "e": (0, 3), "f": (0, 4)}
        t = [record(k, 1, 3) for k in "abcd"] + [record("e", 6, 7), record("f", 1, 2) | dict(region="Q")]
        idx, weights, support, _ = history._spatial(self.val[0], t, points)
        self.assertEqual(idx, [0, 1, 2])
        self.assertTrue(support)
        np.testing.assert_allclose(weights["all_sites"], [.5, .5, 1])
        self.assertGreater(weights["nearby"][0], weights["nearby"][2])
        with patch.object(history, "_coordinates", return_value=points):
            rows = history.p44(dict(snapshot=None, **{"sicily-greek": t + self.val}), "full", "cpu", self.stage)
        self.assertTrue(all(r["n"] == 1 for r in rows))

    def test_atlas_uses_uncrossed_intervals_and_escapes_locality(self):
        history._atlas(self.train, self.stage)
        evidence = (self.stage / "evidence.html").read_text()
        self.assertIn("200–1 BCE", evidence)
        self.assertIn("2 of 3", evidence)
        self.assertNotIn("γ", evidence)
        history._atlas([self.train[0] | dict(region="<b>")], self.stage, {"a": (1., 2.)})
        self.assertIn("&lt;b&gt;", (self.stage / "evidence.html").read_text())

    def test_routes_reweight_only_direct_edges_and_match_distance(self):
        places = {0: (0, 0), 1: (0, 1), 2: (0, 1.01), 3: (0, 3), 4: (0, 3.5)}
        network = places, {frozenset([0, 1]), frozenset([0, 4])}
        mapping = dict(q=0, a=1, b=2, c=3, d=4)
        t = [record(k, 1, 3) for k in "abc"] + [record("d", 6, 7)]
        indices, weights, support, _ = history._spatial(self.val[0], t, mapping, network)
        self.assertEqual(indices, [0, 1, 2])
        self.assertTrue(support)
        np.testing.assert_allclose(weights["distance_route"]/weights["distance"], [2, 1, 1])
        indices, _, _, _ = history._matched(self.val[0], t, mapping, network)
        self.assertEqual(indices, [0, 1])
        self.assertFalse(history._matched(self.val[0], [t[0], t[2]], mapping, network)[2])
