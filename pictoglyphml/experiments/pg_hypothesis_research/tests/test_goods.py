import json
import tempfile
import unittest
import unicodedata as ud
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_hypothesis_research import goods
from pictoglyphml.experiments.pg_extended_research.common import json_write, sha


def case(parent, marker, amount, positive=False):
    return goods.measures.Case(parent, parent, 1, 1, marker, positive, str(amount))


class GoodsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def test_histograms_weight_parents_and_keep_singletons(self):
        rows = [case("a", "X", 1)] * 12 + [case("b", "X", 30), case("c", "Y", 4)]
        hist = goods._profiles(rows, "cpu")
        self.assertEqual(hist["X"][1], 2)
        np.testing.assert_array_equal(hist["X"][0], np.tile([.5, 0, 0, 0, .5], (100, 1)))
        self.assertEqual([goods._bucket(case("g", "x", n)) for n in (1, 2, 4, 5, 9, 10, 29, 30)], [0, 1, 1, 2, 2, 3, 3, 4])

    def test_queried_role_is_held_out_and_ties_share_credit(self):
        profiles = goods._profiles([case("a", "X", 1), case("b", "Y", 1), case("c", "Z", 1)], "cpu")
        key = dict(X="one", Y="two", Z="three")
        def predict():
            return goods._rank(profiles["X"][0], "X", profiles, key)
        before = predict()
        key["X"] = "two"
        after = predict()
        self.assertEqual(before[0], sorted(["two", "three"]))
        for x, y in zip(before, after):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(goods._credit(before[1], 1)[0], .5)
        self.assertEqual(goods._rank(None, "missing", profiles, key)[0], [])

    def test_missing_form_scores_zero_and_amounts_cannot_change_estimate(self):
        train = [case("a", "VIN", 1), case("b", "OLE", 1), case("a", "BOS", 3)]
        profiles = goods._profiles(train, "cpu")
        held = [case("v", "VIN", 1), case("w", "VIR", 20)]
        scores = goods._roles(train, held, profiles, self.path)
        self.assertEqual(scores[0]["value"], .5)
        def test_amounts(rows):
            goods._amounts(train, rows, profiles, {}, self.path)
            audit = json.loads((self.path / "p77-linear-a-counts.json").read_text())
            return [r["top"] for r in audit["validation"]]
        self.assertEqual(test_amounts(held), test_amounts([r._replace(amount="42") for r in held]))
        self.assertTrue(all(x["status"] == "BLOCKED_DATA" for x in goods._roles([], held, {}, self.path)))

    def test_no_gap_bridging_or_translation_use(self):
        letter = ud.lookup("LINEAR A SIGN A574")
        number = ud.lookup("AEGEAN NUMBER TEN")
        glyphs = letter + "?" + number + letter + "\n" + number + letter + number + letter + letter
        doc = dict(id="HT1", glyphs=glyphs, translations=["must stay out"])
        events = list(goods._glyphs({"x": [doc]}, {"x"}))
        self.assertEqual([x["integer"] for x in events], [None, None, True, False, None])
        self.assertNotIn("must stay out", repr(events))
        with self.assertRaisesRegex(ValueError, "Repeated"):
            goods._external([case("x", "X", 1)], events, "cpu", self.path)

    def test_quarantine_alias_and_keep_unmatched_outside_graph(self):
        letter = ud.lookup("LINEAR A SIGN AB164")
        other = ud.lookup("LINEAR A SIGN AB131A")
        glyphs = letter + other + ud.lookup("AEGEAN NUMBER TWO")
        doc = dict(id="HT1", glyphs=glyphs)
        mark = dict(kind="logogram", series="AB", number=164, sign="VIN")
        docs = {"held": [dict(id="HT 1", attestations=[mark, dict(mark, sign="*164")])]}
        entries = {"held": [doc], "unmatched": [dict(doc, id="HT2")]}
        goods._audit(docs, entries, [dict(group="held")], self.path)
        audit = json.loads((self.path / "p78-focus.json").read_text())
        self.assertEqual(audit["ab164_unresolved"][0]["gorila_counts"], dict(AB131A=1, AB164=1))
        self.assertEqual([r["relation"] for r in audit["observations"]], ["inconclusive"])
        self.assertEqual(audit["observations"][0]["group"], "held")
        self.assertEqual(audit["unmatched_shelfmarks"][0]["group"], "unmatched")
        rows = goods._external([], audit["held"], "cpu", self.path)
        self.assertTrue(all(r["n"] == 0 and r["status"] == "BLOCKED_DATA" for r in rows))

    def test_paired_study_and_guarded_splits(self):
        sigla, damos, other = [], [], []
        data = {"cache": self.path, "linear-a": [], "linear-b": []}
        glyphs = ud.lookup("LINEAR A SIGN A610") + ud.lookup("AEGEAN NUMBER ONE") + ud.lookup("LINEAR A SIGN A303") * 2
        for i in range(26):
            marker = dict(series="A", number=610, sign="masked", kind="logogram")
            sigla.append(dict(id=f"HT {i}", typology="Tablet", attestations=[marker, dict(marker, number=707, kind="fraction"),
                                                                          dict(marker, number=303, kind="syllable")]))
            damos.append(dict(id=str(i), trismegistos=str(i), content="VIN 4 OLE 3 BOS 1"))
            other.append(dict(id=f"HT{i}", support="Tablet", glyphs=glyphs, lines=[["X", "4"], ["Y", "3"]]))
            for name, suffix in [("linear-a", f"HT {i}"), ("linear-b", str(i))]:
                data[name].append(dict(group=f"{name}:{suffix}", split="train" if i < 20 else "validation",
                                       ordered=True, tokens=["x"], sequences=[["x"]]))
        json_write(self.path / "sigla-corpus.json", dict(documents=sigla))
        json_write(self.path / "damos-corpus.json", dict(documents=damos))
        path = self.path / goods.numbers.FILE
        json_write(path, other)
        with patch.object(goods.numbers, "SOURCE", (goods.numbers.SOURCE[0], path.stat().st_size, sha(path))):
            for phase in ("P77", "P78"):
                selected, full = [goods.run(phase, data, arm, "cpu", self.path) for arm in ("selected-17", "full")]
                for x, y in zip(selected, full, strict=True):
                    self.assertEqual((x["n"], x["eval_sha256"]), (y["n"], y["eval_sha256"]))
                    self.assertLess(x["train_n"], y["train_n"])
                    self.assertIsNotNone(y["value"])
            data["linear-a"][-1]["split"] = "test"
            with self.assertRaises(ValueError):
                goods.run("P78", data, "full", "cpu", self.path)
