import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.experiments.pg_hypothesis_research import ledger as l


def doc(name, text):
    return dict(id=name, lines=[line.split() for line in text.split(";")])


def fixture():
    names = ["linear-a:HT " + str(i) for i in range(1, 7)]
    rows = [dict(group=g, tokens=["a"], ordered=True, sequences=[["a"]], split="train" if i < 4 else "validation")
            for i, g in enumerate(names)]
    docs = {
        names[0]: [doc("HT1", "KI-RO;A 1;B 1;KU-RO 2")],
        names[1]: [doc("HT2", "KI-RO;A 1;B 2;KU-RO 3")],
        names[2]: [doc("HT3", "KI-RO;A 1;B 1;C 2")],
        names[3]: [doc("HT4", "D;A 1;B 2;C 7")],
        names[4]: [doc("HT5a", "KI-RO;X 1;Y 2;KU-RO 5;A 1"), doc("HT5b", "Z 1;Q 2;KU-RO 4;PO-TO-KU-RO 10")],
        names[5]: [doc("HT6", "F;X 3;Y 4;KU-RO 7")],
    }
    return rows, docs


class LedgerTests(unittest.TestCase):
    def test_exact_fraction_divider_and_uncertain_break(self):
        group = "linear-a:HT 1"
        docs = {group: [doc("HT1", "P 𐄁 5 ³⁄₄;A 3;B ¹⁄₂;KU-RO 10;?;C 7;KU-RO 17;D U 3;E V 2;KU-RO V 5")]}
        audit = l._totals([dict(group=group)], docs)
        case, = audit["checks"]
        self.assertEqual(case["rules"]["prefix"]["difference"], "13/2")
        self.assertEqual(case["divider_test"]["difference"], "3/4")
        self.assertTrue(case["fractional"])
        self.assertEqual([x["row"] for x in audit["excluded"]], [7,10])
        self.assertEqual([x["relation"] for x in l._total_notes(audit, "validation")],
                         ["challenges", "inconclusive", "inconclusive"])

    def test_original_prefix_matches_p67_and_reset_preserves_misses(self):
        rows, docs = fixture()
        docs[rows[0]["group"]] = [doc("HT1", "A 2;B 3;KU-RO 5;X 2;Y 1;KU-RO 3")]
        actual = l._totals(rows, docs)["checks"]
        codes = {l.SUM: 0}
        old = [x for x in l.arithmetic._cases("P67", rows, docs, codes) if x["marker"] == 0]
        for x, y in zip(actual, old, strict=True):
            for field in ("exact", "difference", "permuted", "expected"):
                self.assertEqual(x["rules"]["prefix"][field], y[field])
        self.assertFalse(actual[1]["rules"]["prefix"]["exact"])
        self.assertTrue(actual[1]["rules"]["reset"]["exact"])
        self.assertEqual(l._fit(actual[:2], "cpu")["rule"], "prefix")

    def test_joint_evidence_does_not_override_component_failures(self):
        rows, docs = fixture()
        part = l._relationships(rows, docs)
        grand, = part["grand_totals"]
        self.assertTrue(grand["exact"])
        self.assertEqual(grand["component_checks"], [False, False])
        self.assertFalse(grand["joint_exact"])
        notes = [x for x in l._relations(part, "validation") if x["subject"] == l.GRAND]
        self.assertEqual([x["relation"] for x in notes], ["supports", "challenges"])
        docs[rows[4]["group"]][1]["lines"].append(["?"])
        broken = l._relationships(rows, docs)
        self.assertEqual(broken["grand_totals"], [])
        self.assertIn("inconclusive", {x["relation"] for x in l._relations(broken, "validation")})

    def test_no_validation_ending_in_forecast(self):
        rows, docs = fixture()
        a, b = [l._relationships(side, docs)["headings"] for side in (rows[:4], rows[4:])]
        expected = l._predictions(a, b, "cpu")
        self.assertGreater(expected[0]["heading"], expected[0]["frequency"])
        self.assertEqual(l._predictions(a, [dict(x, last="other") for x in b], "cpu"), expected)
        self.assertEqual(expected[-1]["heading"], expected[-1]["frequency"])

    def test_cohort_identical_and_sparse_training_blocked(self):
        rows, docs = fixture()
        with tempfile.TemporaryDirectory() as tmp, patch.object(l.structure, "tablets", return_value=docs):
            path = Path(tmp)
            data = {"cache": path, "linear-a": rows}
            for phase in ("P75", "P76"):
                full, small = [l.run(phase, data, arm, "cpu", path) for arm in ("full", "selected-17")]
                self.assertEqual(full[0]["eval_sha256"], small[0]["eval_sha256"])
                self.assertEqual(full[0]["control"], full[1]["method"])
                if phase == "P76":
                    self.assertTrue(all(r["status"] == "BLOCKED_DATA" for r in small))
                audit = json.loads(next(path.glob(phase.lower() + "*.json")).read_text())
                self.assertTrue(any(o["split"] == "validation" for o in audit["observations"]))
            rows[-1]["split"] = "test"
            with self.assertRaises(ValueError):
                l.run("P75", data, "full", "cpu", path)
