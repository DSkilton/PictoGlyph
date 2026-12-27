import csv
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

from pictoglyphml.experiments.pg_translation_research import words as w


def _clause_fixture():
    return [w.sources.Clause(r["id"], "topic", ("d",) * 90, {"kom": ("g",) * 90}, r)
            for r in w.sources.read_table("passages.csv")]


def _stream(rows):
    xml = "".join(f'<w n="{uid}" tp="{key}"><text>{token}</text><refs nrefs="{refs}"/></w>'
                  for uid, key, token, refs in rows)
    return ET.fromstring(f"<wds>{xml}<w><text>###</text></w><w><text>English</text></w></wds>")


class WordTests(unittest.TestCase):
    def test_pinned_occurrences_and_provenance(self):
        items = _clause_fixture()
        panel = w.canopus_panel(items)
        self.assertEqual(Counter(r["panel"] for r in panel), {"original": 29, "direct": 46, "contextual": 17})
        for field in ("d_index", "g_offset"):
            self.assertEqual(len({(r["id"], int(r[field])) for r in panel}), 92)
        items[1].evidence["page"] = "wrong"
        with self.assertRaises(ValueError):
            w.canopus_panel(items)
        with self.assertRaises(ValueError):
            w._pinned_csv(w.ADDITIONS, "x")
        with self.assertRaises(ValueError):
            w.canopus_panel(items + items[:1])

    def test_review_is_score_blind_and_escaped(self):
        items = _clause_fixture()
        case = dict(w.canopus_panel(items)[0], label="<script>", predictions=["answer123"])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            w._review(items, [case], root)
            page = (root / "review.html").read_text()
            self.assertIn("&lt;script&gt;", page)
            self.assertNotIn("answer123", page)
            with (root / "review.csv").open() as f:
                self.assertEqual(list(csv.DictReader(f))[0]["decision"], "PENDING")

    def test_complete_reciprocal_groups_only(self):
        d = _stream([("a","1","a","j"), ("b","1","b","j"), ("c","2","c","k"), ("d","2",".","k"),
                     ("e","3","e","l"), ("f","4","f",""), ("g","3","g","l")])
        g = _stream([("j","1","j","a|b"), ("k","2","k","c|d"), ("l","3","l","e|g")])
        self.assertEqual(list(w._span_table(4, (d,g))), [{"section": 4, "tp": "1", "D": (0, 2), "G": (0, 1)}])
        g.find("w/refs").set("nrefs", "b")
        with self.assertRaises(ValueError):
            list(w._span_table(4, (d,g)))

    def test_span_inventory_and_split_guards(self):
        windows = w._windows("abcdefghij")
        self.assertEqual(len(set(windows)), 52)
        self.assertNotIn((0, 9), windows)
        self.assertNotIn((9, 2), windows)
        with self.assertRaises(ValueError):
            w._phrase_fold({}, [], "DG", [1], [1], "cpu", 0)
        with self.assertRaises(ValueError):
            w._phrase_fold({}, [], "DG", [1], [2, 2], "cpu", 0)
        with self.assertRaises(ValueError):
            w._form("abc", (-1, 1))

    def test_unseen_target_moves_without_affecting_scores_or_training(self):
        streams = {"D": {1: ("az","bz"), 2: ("az",)}, "G": {1: ("aa","bb"), 2: ("aa","bb","cc")}}
        groups = [dict(section=1, D=(i, 1), G=(i, 1), tp=str(i)) for i in range(2)]
        held = dict(section=2, D=(0, 1), G=(1, 2), tp="3")
        with patch.object(w.roles, "_projections", wraps=w.roles._projections) as fit:
            def run(case):
                return w._phrase_fold(streams, groups + [case], "DG", [1], [2], "cpu", 0)[0]
            a, b = run(held), run(dict(held, G=(2, 1)))
            self.assertEqual([r["first"] for r in a], [r["first"] for r in b])
            self.assertEqual(len(a), 6)
            self.assertEqual(fit.call_args_list[0].args, fit.call_args_list[2].args)
            self.assertEqual(fit.call_args_list[0].args[0], [("az", "aa"), ("bz", "bb")])
            self.assertEqual(a[0]["top1"], 1/6)
            self.assertEqual(a[0]["top3"], 3/6)
            self.assertEqual(a[0]["relation"], "one-to-many")
            self.assertFalse(b[3]["supported"])
            self.assertEqual(b[3]["top3"], 0.)

    @unittest.skipUnless(os.getenv("PG_ROSETTA_DATA") and os.getenv("PG_CANOPUS_DATA"), "Offline public cache needed")
    def test_offline_p35_and_p36(self):
        raw, c, _ = w.corpus.load(Path(os.environ["PG_ROSETTA_DATA"]) / "ugarit.zip")
        clauses, _ = w.sources.load(Path(os.environ["PG_CANOPUS_DATA"]), True)
        data = dict(rosetta=c, canopus=clauses, archive=raw)
        for fn, key, n in ((w.p35, "canopus-all-DG", 92), (w.p36, "rosetta-multi-DG", 190)):
            with tempfile.TemporaryDirectory() as d:
                rows = fn(data, "full", "cpu", Path(d))
                subset = [r for r in rows if r["dataset"] == key]
                self.assertEqual({r["n"] for r in subset}, {n})
                self.assertEqual(len({r["eval_sha256"] for r in subset}), 1)
