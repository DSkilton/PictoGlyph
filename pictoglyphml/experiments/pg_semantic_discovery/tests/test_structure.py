import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pictoglyphml.experiments.pg_semantic_discovery import structure as s


class StructureTests(unittest.TestCase):
    def test_embedded_form_requires_standalone_training_parents(self):
        a = [("a", ("1","2"))] * 2
        b = [("c", ("1","2")), ("d", ("3","1","2")), ("e", ("3","1","2"))]
        self.assertEqual(s._extensions(a, b, "suffix"), [])
        a.append(("b", ("1","2")))
        self.assertEqual(s._extensions(a, b, "prefix"), [])
        found, = s._extensions(a, b, "suffix")
        self.assertEqual(found["held_groups"], ["d","e"])
        self.assertEqual(found["training_groups"], ["a","b"])

    def test_edges_hide_whole_affix_and_need_two_visible_signs(self):
        words = [("a",tuple(w)) for w in ("ABC", "ABCD")]
        self.assertEqual(list(s._edges(words, "suffix", 2)), [("a", ("A","B"), ("B",), ("C","D"))])
        self.assertEqual(list(s._edges(words, "prefix", 2)), [("a", ("C","D"), ("C",), ("A","B"))])

    def test_no_cross_word_or_gap(self):
        def token(n, word):
            return dict(kind="syllable", series="AB", number=n, word=word)
        docs = {"a": [dict(attestations=[token(1,0), token(2,0), token(3,None), token(4,2), dict(kind="blank",word=2)])]}
        self.assertEqual(list(s._words([dict(group="a")], docs)), [("a", ("AB1","AB2"))])

    def test_identical_base_excluded_and_answers_hidden(self):
        train = list(s._edges([("a", tuple("AAB")), ("b", tuple("BAA")), ("c", tuple("CAB"))], "prefix", 1))
        val = list(s._edges([("e", tuple("XAB")), ("f", tuple("ZBA"))], "prefix", 1))
        _, scores = s._scores(train, val, "cpu")
        np.testing.assert_array_equal(scores["profile"][0], [0,3,0])
        other = [(*q[:-1], ("A",)) for q in val]
        _, again = s._scores(train, other, "cpu")
        for method in scores:
            np.testing.assert_array_equal(again[method], scores[method])

    def test_zero_support_ties_and_parent_overlap(self):
        train = list(s._edges([("a", tuple("AAB")), ("b", tuple("BAB"))], "prefix", 1))
        held = list(s._edges([("c", tuple("AAB")), ("d", tuple("BAC")), ("e", tuple("ZAC"))], "prefix", 1))
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            result = s._panel("linear-a-prefix1", train, held, "cpu", stage)
            self.assertAlmostEqual(result[0]["value"], 1/6)
            audit = json.loads((stage / "linear-a-prefix1.json").read_text())
            self.assertEqual(audit["validation"][0]["profile"]["winners"], [])
            with self.assertRaisesRegex(ValueError, "Shared"):
                s._panel("x", train, train, "cpu", stage)
            self.assertTrue(all(q["status"] == "BLOCKED_DATA" for q in s._panel("x", train[:1], held, "cpu", stage)))

    def test_opening_requires_two_objects_and_reports_counterevidence(self):
        head = [["H", "𐄁", "R"]] + [["L","1"]] * 3
        docs = {k:[dict(id=k,lines=head + tail)] for k, tail in
                (("a", [["T","3"]]), ("b", [["T","3"]]), ("c", [["—"], ["T","3"]]), ("d", [["T","3"]]))}
        train, val = [list(s._lists([dict(group=x) for x in split], docs)) for split in ("ab","cd")]
        self.assertFalse(s._headings(train[:1]*2, val))
        header = s._headings(train, val)[0]
        self.assertEqual(header["recurrent_closers"], ["T"])
        self.assertEqual([v["unit_sum"] for v in header["validation"]], [False,True])
        self.assertIsNone(header["validation"][0]["after_ones"])
        formulas = s._formulas(list(s._list_cases(train)), list(s._list_cases(val)))
        self.assertEqual(formulas[0]["confirmed"], ["d"])
        self.assertEqual(formulas[0]["contradicted"], ["c"])
