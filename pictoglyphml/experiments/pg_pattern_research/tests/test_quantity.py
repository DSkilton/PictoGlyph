import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pictoglyphml.experiments.pg_pattern_research import quantity as q


def panel(*rows):
    return [dict(group=str(i)) for i in rows]


def fixture(num, label="X", target="5"):
    return dict(id=str(num), lines=[["FIRST", "2"], ["SECOND", "3"], [label, target]])


class QuantityTests(unittest.TestCase):
    def test_fractions_exact_and_no_crossing_qualifiers_gaps_or_faces(self):
        first = dict(id="a", lines=[["X", "W", "¹⁄₃"], ["Y", "W", "¹⁄₆"], ["Z", "W", "¹⁄₂"],
                                    ["Z", "T", "2"], ["?","1"], ["Z", "T", "2"]])
        second = dict(id="b", lines=[["Z", "T", "2"], ["T", "6"], ["X", "4"], ["A", "2"]])
        cases = list(q._cases(panel(1), {"1": [first, second]}, {}, 0, 3))
        self.assertEqual([(r["document"], r["row"]) for r, _ in cases], [("a", 2), ("a", 3), ("b", 3), ("b", 4)])
        self.assertEqual(cases[1][0]["predictions"]["subtotal"], dict(exact=True, expected="1/2", difference="0"))
        self.assertEqual(cases[3][0]["predictions"]["difference"]["expected"], "2")
        self.assertTrue(cases[3][1]["difference"][0])
        self.assertEqual(set(cases[0][1]), {"repeat", "double"})
        with self.assertRaisesRegex(ValueError, "Repeated"):
            list(q._cases(panel(1), {"1": [first, first]}, {}, 0, 3))

    def test_integer_precision_and_permutations(self):
        doc = dict(lines=[["A", str(10**21)], ["B", str(2*10**21)], ["C", "1"]])
        run = next(q.arithmetic._runs(doc, {}))
        scale, matrix = q._amounts(run, np.random.default_rng(5), 19)
        self.assertEqual(scale, 1)
        self.assertEqual(matrix[0].tolist(), [10**21, 2*10**21, 1])
        for row in matrix:
            self.assertEqual(sorted(row), sorted(matrix[0]))

    def test_held_changes_cannot_fit_and_anonymous_renaming_does_not_change_votes(self):
        training, held = panel(1, 2, 3, 4), panel(5, 6)
        def experiment(label, target):
            tablets = {str(i): [fixture(i, label, target if i == 6 else "5")] for i in range(1,7)}
            with tempfile.TemporaryDirectory() as tmp:
                rows = q._evaluate((training, held), tablets, "full", "cpu", Path(tmp), 99)
                audit = json.loads((Path(tmp) / "p95.json").read_text())
                return rows, audit
        original, audit = experiment("X", "6")
        updated, changed = experiment("X", "5")
        renamed, _ = experiment("Y", "6")
        self.assertEqual(original, renamed)
        self.assertEqual(original[0]["value"], .5)
        self.assertEqual(updated[0]["value"], 1.)
        self.assertEqual(original[0]["eval_sha256"], updated[0]["eval_sha256"])
        self.assertEqual(audit["training_search"], changed["training_search"])
        self.assertEqual(audit["validation"][-1]["predictions"]["subtotal"]["difference"], "1")

    def test_support_counts_once_and_abstentions_stay_in_denominator(self):
        docs = {"1": [fixture("a"), fixture("b")], "2": [fixture("c", "OTHER")]}
        codes = {}
        cases = list(q._cases(panel(1, 2), docs, codes, 1, 19))
        search = q._search(cases, "cpu", 19)
        self.assertEqual(search[codes["X"], "subtotal"]["hits"], 1)
        self.assertNotIn(codes["X"], q._nominate(search))
        score = q._score(cases, {codes["X"]: "subtotal"}, 19, 0)
        self.assertEqual((score["parents"], score["covered"], score["verified"]), (2,1,1))
        self.assertIsNone(q._score(cases, {}, 19, 0)["p"])

    def test_maximum_null_and_tied_roles(self):
        row = dict(group="HT", marker=2, position=3, length=4)
        checks = dict(repeat=np.array([1, 0, 0, 0], dtype=bool), double=np.array([0, 1, 0, 0], dtype=bool))
        results = q._search([(row, checks)], "cpu", 3)
        self.assertEqual(results[2, "repeat"]["p_max"], .5)
        tied = dict(hits=2, excess_numerator=92)
        self.assertEqual(q._nominate({(1, "repeat"): tied, (1,"double"): tied}), {})

    def test_empty_study_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = q._evaluate((panel(1), panel(2)), {}, "full", "cpu", Path(tmp), 19)
            self.assertTrue(all(r["status"] == "BLOCKED_DATA" and r["value"] is None for r in rows))
