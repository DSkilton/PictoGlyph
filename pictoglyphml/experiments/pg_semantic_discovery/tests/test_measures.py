import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_extended_research.common import json_write, sha
from pictoglyphml.experiments.pg_semantic_discovery import measures as m


class MeasureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)

    def test_only_one_clean_amount_and_no_interpretations(self):
        examples = [["A", "2"], ["B", "¹⁄₂"], ["A", "B", "2", "⅝"], ["*305", "≈ ¹⁄₆"], ["1", "¹⁄₂"],
                    ["A", "X[" ,"5"], ["A", "3", "B", "4"], ["6"], ["A", "1⁄0"], ["A", "³⁄₃"], ["A", "0"]]
        docs = [dict(id=name, support="Tablet", lines=examples, translations=["SENSITIVE"]) for name in ("HT7", "HT7+9")]
        cases = list(m._amounts([dict(group="linear-a:HT 7")], m.numbers._tablets(docs)))
        self.assertEqual([(q.marker, q.positive, q.amount) for q in cases], [("A", False, "2"), ("B", True, "¹⁄₂"), ("B", True, "2 ⅝")])
        self.assertNotIn("SENSITIVE", repr(cases))

    def test_components_do_not_bridge_lines_or_damage(self):
        doc = dict(id="B", content=".1 P 3 V 1\n.2 X 4 A 4[ Y 8\nM 3 , X 4\nS 3")
        cases = list(m._components([dict(group="g")], {"g": doc}))
        self.assertEqual([(c.marker, c.preceding_pair) for c in cases if c.positive], [("V", ("P", "3"))])
        self.assertEqual([c.marker for c in cases], ["P", "V", "X", "Y", "M", "X", "S"])

    def test_training_ignores_logogram_annotations(self):
        sign = dict(kind="syllable", series="AB", number=25)
        frac = dict(kind="fraction", series="A", number=700)
        doc = dict(id="tablet", typology="Tablet", attestations=[sign, dict(sign, kind="blank"), frac, sign, frac, sign])
        docs = {"g": [doc, dict(doc, id="other", attestations=[frac])]}
        def stream(training):
            return list(m._signs([dict(group="g")], docs, training))
        baseline = stream(True)
        self.assertEqual([c.positive for c in baseline], [False, True, False])
        self.assertTrue(all(not c.positive for c in stream(False)))
        sign.update(kind="logogram", sign="READING")
        self.assertEqual(baseline, stream(True))
        self.assertTrue(all(c.positive for c in stream(False)))

    def test_group_weighting_relabelling_and_repeated_parent_guard(self):
        panel = [m.Case("a", "A", 1, 1, "Y", True)] * 3 + [m.Case("b", "B", 1, 1, "Y", False),
                 m.Case("a", "A", 2, 1, "X", False), m.Case("c", "C", 2, 1, "Z", True)]
        ids, scores, counts = m._profiles(panel, "cpu")
        self.assertEqual(counts[ids["Y"]], 2)
        self.assertAlmostEqual(scores[0, ids["Y"]], (1 + 2 * 4/6) / 4)
        self.assertEqual(scores[0, ids["X"]], scores[0, -1])
        self.assertEqual(m._candidates(panel, ids, scores[0]), [])
        renamed = [c._replace(marker="alias" + c.marker, amount="irrelevant") for c in panel]
        np.testing.assert_array_equal(scores, m._profiles(renamed, "cpu")[1])
        with self.assertRaisesRegex(ValueError, "parent"):
            m._evaluate("P70", "mock", panel, panel, "cpu", self.path, "")
        blocked = m._evaluate("P70", "mock", panel, [], "cpu", self.path, "")
        self.assertTrue(all(r["status"] == "BLOCKED_DATA" for r in blocked))

    def test_held_roles_only_score_and_unseen_remain(self):
        train = [m.Case(str(i), "a", 1, 1, label, label == "X") for i in range(4) for label in "XY"]
        val = [m.Case(str(i), "v", 1, 1, label, label == "X") for i in range(4, 7) for label in "XYZ"]
        def evaluate(rows):
            results = m._evaluate("P70", "mock", train, rows, "cpu", self.path, "")
            audit = json.loads((self.path / "p70-mock.json").read_text())
            self.assertEqual(results[0]["n"], 9)
            self.assertEqual(audit["validation"][2]["training_parents"], 0)
            self.assertEqual(len(audit["shuffled_average_precision"]), 99)
            return results[0]["value"], audit["candidates"], [r["score"] for r in audit["validation"]]
        first, second = evaluate(val), evaluate([r._replace(positive=not r.positive) for r in val])
        self.assertEqual(first[0], 1)
        self.assertLess(second[0], 1)
        self.assertEqual(first[1:], second[1:])

    def test_real_adapters_with_paired_panels(self):
        data = {"cache": self.path, "linear-a": [], "linear-b": []}
        sigla, damos, entries = [], [], []
        for i in range(30):
            split = "train" if i < 25 else "validation"
            mark = dict(kind="logogram", series="AB", number=8)
            frac = dict(kind="fraction", series="A", number=707)
            sigla.append(dict(id=f"HT {i}", typology="Tablet", attestations=[mark, frac, dict(mark, kind="syllable", number=5)]))
            damos.append(dict(id=str(i), trismegistos=str(i), content="X 1 Y 2"))
            entries.append(dict(id=f"HT{i}", support="Tablet", lines=[["X", "1"], ["Y", "¹⁄₂"]]))
            for name, group in [("linear-a", f"linear-a:HT {i}"), ("linear-b", f"linear-b:{i}")]:
                data[name].append(dict(group=group, split=split, tokens=["a"], sequences=[["a"]], ordered=True))
        json_write(self.path / "sigla-corpus.json", dict(documents=sigla))
        json_write(self.path / "damos-corpus.json", dict(documents=damos))
        path = self.path / m.numbers.FILE
        json_write(path, entries)
        with patch.object(m.numbers, "SOURCE", (m.numbers.SOURCE[0], path.stat().st_size, sha(path))):
            for phase in ("P69", "P70"):
                small, full = (m.run(phase, data, arm, "cpu", self.path) for arm in ("selected-17", "full"))
                for a, b in zip(small, full, strict=True):
                    self.assertEqual((a["n"], a["eval_sha256"]), (b["n"], b["eval_sha256"]))
                    self.assertLess(a["train_n"], b["train_n"])
                    if b["method"] == "profile":
                        self.assertEqual(b["value"], 1)
