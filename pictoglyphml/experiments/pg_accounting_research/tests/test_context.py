import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pictoglyphml.experiments.pg_accounting_research import context as c
from pictoglyphml.experiments.pg_hypothesis_research import graph


def case(group, cue="GRA", y=1, site="HT"):
    return dict(group=group, cue=cue, site=site, y=y)


def doc(lines, hand="HT Scribe 1"):
    return dict(id="HT1", lines=[line.split() for line in lines], scribe=hand)


class AccountingContextTests(unittest.TestCase):
    def test_exact_markers_only_and_missing_hand(self):
        group = "linear-a:HT 1"
        rows = [dict(group=group)]
        lines = ["A GRA 2 ¹⁄₂", "GRA VIN 2", "VIN 10", "CYP ?", "X+OLE 4", "GRA+X OLE 3",
                 "VIN X 2", "KU-RO GRA 5", "PO-TO-KU-RO 9", "OLE ³⁄₄", "GRA 𐄁 2"]
        docs = {group: [doc(lines), dict(doc([], "HT Scribe 2"), id="HT1b")]}
        frac = list(c._cases(rows, docs, "marker", "fractions"))
        tens = list(c._cases(rows, docs, "marker", "tens"))
        self.assertEqual([(x["cue"], x["y"]) for x in frac], [("GRA", 1), ("VIN", 0), ("OLE", 1)])
        self.assertEqual([x["y"] for x in tens], [0, 1, 0])
        self.assertEqual([x["row"] for x in frac], [x["row"] for x in tens])
        scribal = list(c._cases(rows, docs, "scribe", "fractions"))
        self.assertGreater(len(scribal), len(frac))
        self.assertTrue(all(x["cue"] is None for x in scribal))
        self.assertFalse({8, 9}.intersection(x["row"] for x in scribal))
        for hand in ("", "HT Scribe ?", "KH Scribe 1"):
            self.assertIsNone(c._scribe([doc([], hand)], "HT"))

    def test_ku_ro_uses_original_prefix_and_signed_difference(self):
        group = "linear-a:HT 1"
        docs = {group: [doc(["A 1", "B ¹⁄₂", "KU-RO 2", "KU-RO 3 ¹⁄₂"])]}
        rows = list(c._cases([dict(group=group)], docs, "scribe", "ku-ro"))
        self.assertEqual([(x["y"], x["difference"]) for x in rows], [(0, "1/2"), (1, "0")])

    def test_equal_tablet_weights_and_unknown_or_singleton_falls_back(self):
        train = [case(1)] * 9 + [case(2), case(3, "VIN", 0), case(4, None, 0)]
        val = [case(5), case(6, "VIN"), case(7, None), case(8, "OLE"), case(9, site="KH")]
        site, p, support, _ = c._predict(train, val, "marker", "cpu")
        self.assertTrue(all(abs(x - .5) < 1e-10 for x in site.tolist()))
        self.assertEqual(support, [2, 1, 0, 0, 0])
        self.assertAlmostEqual(float(p[0, 0]), .75)
        self.assertEqual(p[0, 1:].tolist(), site[1:].tolist())
        blind = [dict(site=x["site"], cue=x["cue"]) for x in val]
        self.assertEqual(c._predict(train, blind, "marker", "cpu")[1].tolist(), p.tolist())

    def test_shuffles_retain_tablets_and_sites(self):
        train = [case(1, "A"), case(1, "B"), case(2, "C"), case(2, "D"), case(3, "E"),
                 case(4, "F", site="KH"), case(4, "G", site="KH")]
        draws = list(c._shuffles(train, "marker"))
        self.assertEqual(set(tuple(d) for d in draws), {tuple("ABCDEFG"), tuple("CDABEFG")})
        train = [case(1, "A"), case(1, "A"), case(2, "B"), case(3, None), case(4, "C", site="KH")]
        hands = list(c._shuffles(train, "scribe"))
        self.assertEqual(set(tuple(d) for d in hands), {("A","A","B",None,"C"), ("B","B","A",None,"C")})

    def test_block_sparse_fit_and_unsupported_held(self):
        with tempfile.TemporaryDirectory() as root:
            for train in ([case(1)], [case(1, "VIN"), case(2, "VIN")]):
                rows = c._panel(Path(root), "P89", "marker", "tens", train, [case(3), case(4)], "cpu")
                self.assertTrue(all(x["status"] == "BLOCKED_DATA" and x["n"] == 2 and x["reason"] for x in rows))
                self.assertFalse(json.loads((Path(root) / "p89-tens.json").read_text())["observations"])

    def test_paired_arms_and_graph(self):
        keys = [f"linear-a:HT {i}" for i in range(1, 15)]
        rows = [dict(group=g, tokens=["A"], split="train" if i < 12 else "validation") for i, g in enumerate(keys)]
        docs = {g: [dict(doc(["GRA 10", "GRA ¹⁄₂", "KU-RO 10 ¹⁄₂"]), id=g.split()[1])] for g in keys}
        data = {"cache": None, "linear-a": rows}
        with tempfile.TemporaryDirectory() as root, patch.object(c.structure, "tablets", return_value=docs):
            for phase in ("P88", "P89"):
                panels = []
                for arm in ("selected-17", "selected-42", "selected-73", "full"):
                    stage = Path(root) / f"{phase}-{arm}"
                    stage.mkdir()
                    result = c.run(phase, data, arm, "cpu", stage)
                    graph.bind(stage, data, arm)
                    self.assertTrue((stage / "witnesses.json").exists())
                    panels.append([(x["dataset"], x["n"], x["eval_sha256"]) for x in result])
                self.assertTrue(all(panel == panels[0] for panel in panels))

    def test_split_guard_precedes_tablet_access(self):
        train = [dict(group="g", split="train")]
        for held in ([dict(group="g", split="validation")], [dict(group="h", split="test")]):
            with patch.object(c, "cohort", return_value=(train, held)), self.assertRaises(ValueError):
                c.run("P88", {}, "full", "cpu", None)
