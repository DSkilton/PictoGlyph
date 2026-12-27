import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

from pictoglyphml.experiments.pg_semantic_discovery import known as k


def word(number, glyph, gloss, pos="N"):
    ref = "P000001.1." + str(number)
    gdl = [dict(gdl_utf8=glyph, id=ref + ".0")]
    return dict(node="l", ref=ref, f=dict(gdl=gdl, gw=gloss, pos=pos, lang="akk-x-neoass"))


class KnownTests(unittest.TestCase):
    def test_hidden_gloss_delimiters_and_ambiguous_references(self):
        one = word(1, "𒀀", "king")
        damaged = word(3, "𒀃", "absent")
        damaged["f"]["gdl"][0]["break"] = "missing"
        events = [one, word(1, "𒀀", "ruler"), word(2, "𒀁", "house"), damaged, word(4, "𒀂", "city"),
                  word(7, "𒀄", "town"), dict(node="d"), word(8, "𒀅", "priest")]
        held = {field: defaultdict(set) for field in ("gloss", "pos")}
        expected = [("𒀀", "𒀁"), ("𒀂",), ("𒀄",), ("𒀅",)]
        self.assertEqual(list(k._assyria(dict(cdl=events), held)), expected)
        self.assertEqual(held["gloss"]["𒀀"], {"king", "ruler"})
        self.assertNotIn("𒀃", held["gloss"])
        for event in events:
            if event["node"] == "l":
                event["f"].update(gw="new", pos="changed", norm="invisible", cf="invisible")
        self.assertEqual(list(k._assyria(dict(cdl=events), None)), expected)

    def test_linear_preprocessing_and_opaque_replay(self):
        runs = list(k._linear(".1  a-ja OLE 12 ] VIR 3\n.2  erasure[ VIN 10"))
        self.assertEqual(runs, [("a-ja", "OLE", "#"), ("VIR", "#"), ("VIN", "#")])
        ids, tokens, groups = k._encode(runs)
        hidden = [[ids[w] + 107 for w in r] for r in runs]
        _, anonymous, boundaries = k._encode(hidden)
        np.testing.assert_array_equal(k._fit(tokens, groups).toarray(), k._fit(anonymous, boundaries).toarray())

    def test_half_credit_for_ties_and_absent_pairs(self):
        labels = np.array([True, True, False, False])
        known = np.array([True, False, True, False])
        self.assertEqual(k._score(labels, known, np.array([1., 0.])), .625)
        self.assertEqual(k._score(labels, known, np.array([1., 1.])), .5)
        self.assertEqual(k._score(labels, ~known, np.array([0., 1.])), .375)

    def test_answers_cannot_affect_profiles_fixed_denominator_and_blocks(self):
        runs = [("a", "x"), ("b", "x"), ("c", "y"), ("d", "y")]
        def score(runs, roles):
            with tempfile.TemporaryDirectory() as temp:
                labels = {letter: set(role) for letter, role in zip("abcd?", roles)}
                rows = k._evaluate("panel", runs, labels, "cpu", Path(temp))
                return rows, json.loads(Path(temp, "p74-panel.json").read_text())

        rows, audit = score(runs, "11222")
        self.assertEqual(rows[0]["n"], 10)
        self.assertEqual(audit["unsupported_pairs"], 4)
        self.assertAlmostEqual(audit["supported_only_auc"]["context"], 1.)
        other, changed = score(runs, "12122")
        predictions = lambda record: [(item["left"], item["right"], item["similarity"]) for item in record["strongest"]]
        self.assertEqual(predictions(audit), predictions(changed))
        self.assertNotEqual(rows[0]["value"], other[0]["value"])
        reduced, _ = score(runs[:3], "11222")
        self.assertEqual(rows[0]["eval_sha256"], reduced[0]["eval_sha256"])
        for empty, roles in (([], "11222"), (runs, "11111"), (runs, "12345"), (runs[:2], "11222")):
            blocked, _ = score(empty, roles)
            self.assertTrue(all(row["status"] == "BLOCKED_DATA" for row in blocked))

    def test_reject_unplanned_and_reserved_before_accessing_files(self):
        with self.assertRaises(ValueError):
            k.run({}, "full-17", "cpu", None)
        with self.assertRaises(ValueError):
            k.run({"linear-b": [dict(split="test", group="x", tokens=["a"])]}, "full", "cpu", None)
