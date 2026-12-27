import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_extended_research.common import json_write, sha
from pictoglyphml.experiments.pg_semantic_discovery import arithmetic as a


def document(name, sequence, **extras):
    return dict(id=name, support="Tablet", lines=[row.split() for row in sequence.split(";")], **extras)


def study_rows():
    return [dict(group=f"linear-a:HT {i}", tokens=["AB1"], ordered=True, sequences=[["AB1"]],
                 split="train" if i <= 4 else "validation") for i in range(1, 7)]


class ArithmeticTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.docs = [
            document("HT1a", "A 2;B 3;S 5", site="Z", scribe="X"),
            document("HT1b", "A 4;B 5;S 9", site="Z", scribe="X"),
            document("HT2", "A 1;B 1;S 2", site="Z", scribe="Y"),
            document("HT3", "A 1;B 2;C 6"),
            document("HT4", "A 2;B 2;C 7"),
            document("HT5a", "A 3;B 4;S 7;D 1", site="Z", scribe="W"),
            document("HT5b", "A 1;B 2;S 4;T 12", site="Z"),
            document("HT6", "A 3;B 7;U 10"),
        ]

    def replay(self, phase="P67", arm="full", rows=None):
        path = self.path / a.numbers.FILE
        json_write(path, self.docs)
        source = a.numbers.SOURCE[0], path.stat().st_size, sha(path)
        with patch.object(a.numbers, "SOURCE", source):
            data = {"cache": self.path, "linear-a": rows or study_rows()}
            metrics = a.run(phase, data, arm, "cpu", self.path)
        audit = self.path / f"{phase.lower()}-{a.PANELS[phase]}.json"
        return metrics, json.loads(audit.read_bytes())

    def test_rational_amounts_and_breaks(self):
        doc = document("HT1", "A U 2 ¹⁄₂;B U ¹⁄₂;S U 3;C W 9;D W 4;E 5;—;A 1;B 2;C 3[;F 1")
        runs = list(a._runs(doc, {}))
        self.assertEqual([len(r) for r in runs], [3, 2, 1, 2, 1])
        self.assertEqual([e.amount for e in runs[0]], [Fraction(5, 2), Fraction(1, 2), 3])
        for invalid in ("C 1 2", "K ³⁄₂", "C 2 ≈ ¹⁄₃", "5", "B 𐄁 1", "D ²⁄₀", "E 0", "C *122"):
            self.assertIsNone(a._entry(invalid.split(), 1, {}))

    def test_recurrence_frozen_across_arms_and_unseen_counts(self):
        full, audit = self.replay()
        selected, _ = self.replay(arm="selected-17")
        self.assertEqual([r["eval_sha256"] for r in full], [r["eval_sha256"] for r in selected])
        self.assertEqual(audit["recurrent_markers"], ["S"])
        candidate, = audit["candidates"]
        self.assertEqual(candidate["training_exact"], 3)
        self.assertEqual(len(candidate["training_exact_parents"]), 2)
        self.assertEqual(candidate["varying_input_parents"], 1)
        self.assertEqual(candidate["scribe"]["supported_elsewhere_n"], 1)
        self.assertEqual(candidate["site"]["supported_elsewhere_n"], 0)
        self.assertEqual((audit["triggered"], audit["verified"]), (2, 1))
        self.assertEqual((full[2]["n"], full[2]["value"]), (5, 1/5))
        self.docs[2]["lines"][-1] = ["M", "2"]
        self.assertFalse(self.replay()[1]["recurrent_markers"])

    def test_grand_total_is_exploratory_and_requires_unbroken_tails(self):
        _, audit = self.replay()
        record, = audit["hierarchy"]["grand_totals"]
        self.assertTrue(record["exact"])
        self.assertEqual([r["amount"] for r in record["components"]], ["7", "1", "4"])
        self.assertEqual([r["exact"] for r in audit["hierarchy"]["subtotals"]], [True, False])
        self.docs[5]["lines"].append(["—"])
        self.assertEqual(self.replay()[1]["hierarchy"]["grand_totals"], [])

    def test_answers_and_label_spelling_cannot_select_candidates(self):
        initial, _ = self.replay()
        for record in self.docs:
            record["translations"] = ["wrong", "owed", "total"]
            for line in record["lines"]:
                line[0] = "X" + line[0]
        replay, audit = self.replay()
        self.assertEqual(audit["recurrent_markers"], ["XS"])
        self.assertEqual([r["value"] for r in initial], [r["value"] for r in replay])
        self.docs[-1]["lines"][-1] = ["XS", "20"]
        self.assertEqual(self.replay()[1]["recurrent_markers"], ["XS"])

    def test_subtraction_direction_and_no_recurrence(self):
        self.docs[5] = document("HT5a", "A 10;B 6;C 4;D 2")
        rows, audit = self.replay("P68")
        self.assertEqual([q["exact"] for q in audit["validation"]], [True, True, False, False, False])
        self.assertEqual(rows[0]["value"], 2/5)
        self.assertFalse(audit["recurrent_markers"])
        self.assertEqual(rows[2]["value"], 0)
        self.assertAlmostEqual(audit["validation"][0]["permuted"], 1/3)

    def test_position_null_keeps_fixed_strata(self):
        train = [dict(marker=i % 2, group=i, exact=True, last=i % 2 == 0, qualifier=()) for i in range(6)]
        masks = a._shuffle(train, [dict(marker=m) for m in (0, 1, 2)], "cpu")
        np.testing.assert_array_equal(masks, np.tile([True, True, False], (a.DRAWS + 1, 1)))

    def test_block_sparse_and_reject_shared_or_reserved(self):
        self.docs.pop()
        rows, _ = self.replay()
        self.assertTrue(all(row["status"] == "BLOCKED_DATA" for row in rows))
        for change in ({"group": "linear-a:HT 1"}, {"split": "test"}):
            rows = study_rows()
            rows[-1].update(change)
            with self.assertRaises(ValueError):
                self.replay(rows=rows)
