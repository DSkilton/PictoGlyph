import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pictoglyphml.experiments.pg_hypothesis_research import patterns as p


class PatternTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.stage = Path(temp.name)

    def test_swaps_preserve_owners_lengths_and_slot_frequencies(self):
        q = [(g, tuple(w)) for g, w in zip("abcbad", ["ABC", "DEFG", "HIJKL", "MNO", "PQRS", "TUVWX"])]
        donors = p._swaps(q, 39)
        np.testing.assert_array_equal(donors[0], np.arange(6))
        self.assertTrue((donors[1:] != donors[0]).any())
        for columns in donors:
            self.assertEqual(sorted(columns.tolist()), list(range(6)))
            self.assertEqual(q[columns[0]][0], q[columns[4]][0])
            self.assertEqual(q[columns[1]][0], q[columns[3]][0])
            self.assertEqual([len(q[i][1]) for i in columns], [len(w) for _, w in q])

    def test_count_each_parent_once_for_each_pair_and_for_screen(self):
        pairs = [[1, 1, 1, 2, 2], [2, 3, 2, 3, 2]]
        counts, peak, pooled = p._counts(pairs, [0, 1, 0, 1, 2], [1, 2, 3], 2, "cpu")
        np.testing.assert_array_equal(counts, [[2, 2, 0], [0, 2, 1]])
        np.testing.assert_array_equal(peak, [2, 2])
        np.testing.assert_array_equal(pooled, [3, 2])

    def test_target_is_explicit_and_never_manufactures_training_support(self):
        train = [("g", p.TARGET), ("g", p.TARGET), ("h", ("P111", "P222"))]
        held = [("a", ("P324", *p.TARGET)), ("b", ("P324", "P001", "P385")), ("c", p.TARGET)]
        rows = p._terminals(train, held, "cpu", self.stage, draws=99)
        audit = json.loads((self.stage / "p79-indus-terminals.json").read_text())
        self.assertEqual(rows[0]["n"], 2)
        self.assertEqual(rows[0]["value"], .5)
        self.assertEqual(rows[2]["value"], 0)
        self.assertFalse(audit["target_in_training_screen"])
        self.assertEqual(audit["standalone_train"], ["g"])
        self.assertEqual(audit["overlap"], ["a"])
        self.assertEqual(audit["held_p324_p385"], ["a", "b"])
        self.assertEqual(audit["candidates"][0]["interior"]["tail"], 1)
        self.assertTrue(any(q["relation"] == "challenges" for q in audit["observations"]))

    def test_exact_target_handles_lengths_and_declines_dependent_runs(self):
        held = [("a", ("A", *p.TARGET)), ("b", ("B", "C", "D")), ("c", ("C", "D", *p.TARGET))]
        result = p._conditional_target(held)
        self.assertEqual(result["probability_by_count"], [0., .5, .5])
        self.assertEqual(result["single_pair_tail"], .5)
        self.assertIsNone(p._conditional_target(held + held[:1]))

    def test_all_pairs_enter_maximum_and_blocked_split(self):
        train = [("x", p.TARGET), ("y", p.TARGET)]
        held = [(str(i), ("P324", *p.TARGET) if i < 2 else ("B", "C", "D")) for i in range(6)]
        rows = p._terminals(train, held, "cpu", self.stage, draws=99)
        q = json.loads((self.stage / "p79-indus-terminals.json").read_text())["candidates"][0]
        self.assertGreater(q["blocks"]["max_tail"], q["blocks"]["tail"])
        self.assertEqual(q["blocks"]["max_tail"], 1.)
        self.assertEqual(rows[1]["value"], rows[3]["value"])
        blocked = p._terminals(train, [], "cpu", self.stage)
        self.assertTrue(all(r["status"] == "BLOCKED_DATA" for r in blocked))
        with self.assertRaisesRegex(ValueError, "Shared"):
            p._terminals(train, [("x", tuple("ABC"))], "cpu", self.stage)

    def test_templates_exclude_repeated_stems_hold_fixed_without_answers(self):
        train = [(g, tuple(w)) for g, w in zip("abcdef", ["AAX", "ABX", "CDY", "CEY", "CFY", "CGY"])]
        held = [("h", tuple("ACX")), ("i", tuple("AAZ"))]
        def replay(panel):
            p._frames("test", train, panel, "cpu", self.stage)
            return json.loads((self.stage / "p80-test.json").read_text())
        a = replay(held)
        b = replay([(g, (*w[:-1], "Q")) for g, w in held])
        self.assertEqual(a["rules"], b["rules"])
        self.assertEqual(a["active"], 1)
        self.assertEqual(a["scored"][0]["templates"]["leaders"], ["X"])
        self.assertEqual(a["scored"][1]["templates"]["leaders"], ["Y"])
        for left, right in zip(a["scored"], b["scored"]):
            for m in ("frequency", "templates"):
                self.assertEqual(left[m]["leaders"], right[m]["leaders"])
                self.assertEqual(right[m]["credit"], 0)

    def test_lists_split_at_damage_and_qualifier_and_document(self):
        rows = [dict(group="g")]
        lines = [["A","Q","1"], ["B","Q","2"], ["C","Q","3"], ["D","2"], ["?"], ["E","1"]]
        docs = {"g": [dict(lines=lines), dict(lines=[["F","3"]])]}
        self.assertEqual([word for _, word in p._lists(rows, docs)], [tuple("ABC"), ("D",), ("E",), ("F",)])
        blocked = p._frames("test", [("a", tuple("ABC"))], [], "cpu", self.stage)
        self.assertTrue(all(r["status"] == "BLOCKED_DATA" for r in blocked))
