import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.experiments.pg_accounting_research import blind


def face(name, *lines):
    return dict(id=name, lines=[line.split() for line in lines])


def parent(*groups):
    return [{"group": g} for g in groups]


class HierarchyTests(unittest.TestCase):
    def test_grand_total_is_distinct_from_component_checks(self):
        docs = [face("HT122a", "A 7", "B 9", "KU-RO 31", "KU-DA 1"),
                face("HT122b", "C 7", "D 8", "KU-RO 65", "PO-TO-KU-RO 97")]
        codes = {}
        case, = blind._nested("122", docs, codes)
        row = blind._decode(case, list(codes))
        self.assertEqual((row["direct"]["expected"], row["direct"]["difference"]), ("96", "1"))
        self.assertEqual((row["expected"], row["adjustment"], row["permuted"]), ("97", ["KU-DA"], 0.25))
        self.assertEqual([p["expected"] for p in row["components"]], ["16", "15"])
        self.assertEqual([n["relation"] for n in blind._nested_notes(row, "validation")],
                         ["challenges", "supports", "challenges"])
        with tempfile.TemporaryDirectory() as tmp:
            metrics = blind._p87([], [case], list(codes), "cpu", Path(tmp))
            self.assertTrue(all(r["status"] == "BLOCKED_DATA" and r["value"] is None for r in metrics))

    def test_eligible_same_and_cross_face_pairs(self):
        docs = [face("Ta", "R 2", "R 3"), face("Tb", "R 1", "X 6", "R 3", "Y 4")]
        items = list(blind._nested("T", docs, {}))
        self.assertEqual(sum(r["same_face"] for r in items), 1)
        self.assertEqual(sum(not r["same_face"] for r in items), 4)
        self.assertEqual([r["exact"] for r in items].count(True), 2)
        same, = [r for r in items if r["same_face"]]
        self.assertEqual(same["components"], [None, None])
        self.assertEqual(list(blind._nested_notes(same, "validation"))[-1]["relation"], "inconclusive")

    def test_no_jumping_gaps_mixed_qualifiers_or_mismatched_faces(self):
        for first in (face("Ta", "R 1", "?"), face("Ta", "R X 1"), face("Ua", "R 1"), face("Ta", "R 1", "X 2", "Y 3")):
            self.assertEqual(list(blind._nested("T", [first, face("Tb", "R 2", "Z 3")], {})), [])
        with self.assertRaises(ValueError):
            list(blind._nested("T", [first, first], {}))


class BlindTests(unittest.TestCase):
    def test_dividers_fractional_terms_and_interleaved_columns(self):
        docs = {"T":[face("T", "A 𐄁 ¹⁄₂", "B U 1", "R 1 ¹⁄₂", "C [?] 2", "K 1", "B 5", "K 3", "D 7", "S 12", "K 4")]}
        cases = blind._scan(parent("T"), docs, {}, True)
        self.assertTrue(cases["broad"][0]["exact"])
        self.assertEqual(cases["broad"][0]["terms"], ["1/2", "1"])
        self.assertEqual(cases["strict"][0]["inputs"], [5, 6])
        self.assertEqual([r["row"] for r in cases["repeated"] if r["exact"]], [10])
        self.assertEqual([r["row"] for r in cases["other"] if r["exact"]], [9])

    def test_two_faces_give_one_vote_and_ties_stay_tied(self):
        docs = {"T":[face("Ta", "A 2", "B 4", "C 6"), face("Tb", "A 1", "B 3", "C 4")],
                "U":[face("U", "A 2", "B 5", "D 7")]}
        train = blind._scan(parent("T", "U"), docs, {}, True)["strict"]
        ranking = blind._ranking(train, blind._fit(train))
        self.assertEqual([(r["rank"], r["recurrent"]) for r in ranking], [(1, False), (1, False)])

    def replay(self, marker="X", outcome=3, extra=False):
        docs = {g:[face(g, "A 2", "B 1", f"{marker} {outcome if g == 'C' else 3}")] for g in "ABC"}
        docs["D"] = [face("D", "A 1", "B 1", "Y 2")]
        docs["E"] = [face("E", "K 4", "V 6", "J 7")]
        panels = parent("E", "A", "B") if extra else parent("A", "B")
        with tempfile.TemporaryDirectory() as tmp, patch.object(blind.aegean, "panels", return_value=(panels, parent("C", "D"))), \
             patch.object(blind.structure, "tablets", return_value=docs):
            rows = blind.run("P90", {"cache": "unused"}, "full", "cpu", Path(tmp))
            audit = json.loads((Path(tmp) / "p90-strict.json").read_bytes())
            frozen = json.loads((Path(tmp) / "p90-blind.json").read_bytes())
            return rows, audit, frozen

    def test_blind_ranking_excludes_spellings_and_held_out_amounts(self):
        rows, audit, frozen = self.replay("KU-RO")
        renamed, _, recoded = self.replay("JUMP")
        _, changed, hidden = self.replay("KU-RO", 4)
        self.assertEqual(frozen, recoded)
        self.assertEqual(frozen, hidden)
        self.assertNotIn("KU-RO", json.dumps(frozen))
        self.assertEqual([r["value"] for r in rows], [r["value"] for r in renamed])
        self.assertEqual((audit["recurrent"], changed["recurrent"]), (["KU-RO"], ["KU-RO"]))
        self.assertEqual((audit["triggered"], audit["verified"], changed["verified"]), (1, 1, 0))
        self.assertAlmostEqual(rows[0]["value"], 0.5)
        self.assertAlmostEqual(rows[2]["value"], 1 / 6)

    def test_evaluation_identity_survives_different_training_vocabularies(self):
        rows, _, _ = self.replay()
        extra, _, _ = self.replay(extra=True)
        self.assertEqual([(r["n"], r["eval_sha256"]) for r in rows], [(r["n"], r["eval_sha256"]) for r in extra])
        self.assertEqual(len({r["eval_sha256"] for r in rows[:3]}), 1)

    def test_each_parent_contributes_one_vote(self):
        cases = parent("T", "T", "T", "U")
        self.assertAlmostEqual(blind._scores(cases, [[0, 0, 0, 1]], "cpu")[0], 0.5)
