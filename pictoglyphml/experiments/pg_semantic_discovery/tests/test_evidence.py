import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pictoglyphml.experiments.pg_semantic_discovery import evidence as e


def cases(groups):
    rows = [dict(group=g, meta={"site":g,"period":None}) for g in groups]
    docs = {g: [dict(id=g, lines=[["L","2"],["R","3"],["T","5"],["—"],["S","7"]])] for g in groups}
    return list(e._cases(rows,docs))


class EvidenceTests(unittest.TestCase):
    def test_features_break_at_damage_and_hide_current_value(self):
        a,b,c = cases("a")
        self.assertNotIn("following", c["features"])
        self.assertNotIn("period", c["features"])
        self.assertTrue(c["features"]["sum"])
        self.assertFalse(c["features"]["difference"])
        self.assertNotIn("T", c["features"].values())
        self.assertNotIn("sum", b["features"])
        self.assertEqual(b["features"]["following"], "T")

    def test_frozen_evidence_and_no_unseen_metadata_vote(self):
        train, held = cases("ab"), cases("cd")
        types, scores, terms = e._predict(train, held, "cpu")
        self.assertFalse(terms["site"].any())
        self.assertFalse(terms["period"].any())
        self.assertFalse(terms["findspot"].any())
        labels, changed, _ = e._predict(train, [dict(q,target="HIDDEN") for q in held], "cpu")
        self.assertEqual(labels, types)
        for method in scores:
            np.testing.assert_array_equal(scores[method], changed[method])
        np.testing.assert_array_equal(scores["combined"], scores["text_numbers"])

    def test_tie_boundary_unknown_and_pairing(self):
        self.assertEqual(e._credit(np.array([3,2,2,2,2]), 4, 3), .5)
        self.assertEqual(e._credit(np.array([3,2,2,2,2]), None, 3), 0)
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            with self.assertRaises(ValueError):
                e.evaluate(cases("ab"), cases("bc"), "cpu", stage)
            result = e.evaluate(cases("ab"), cases("cd"), "cpu", stage)
            self.assertEqual(len({r["eval_sha256"] for r in result}), 1)
            data = json.loads((stage/"p73-linear-a-evidence.json").read_text())
            self.assertEqual(data["paired_equal_group"]["text_numbers"]["interval95"], [0,0])
            for case in data["validation"]:
                for candidate in case["candidates"]:
                    self.assertAlmostEqual(candidate["log_prior"]+sum(candidate["terms"].values()), candidate["score"])
