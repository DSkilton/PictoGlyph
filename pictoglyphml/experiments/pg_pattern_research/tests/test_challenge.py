from collections import Counter
from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pictoglyphml.experiments.pg_pattern_research import challenge


def parent(i, text, *, train=True, name="indus"):
    runs = [list(run) for run in text.split()]
    return dict(group=f"{name}:T {i}", ordered=True, sequences=runs, split="train" if train else "validation",
                tokens=[s for run in runs for s in run], meta=dict(answer="do not use"))


def script(name):
    return [parent(i, seq, train=i<6, name=name) for i, seq in enumerate(
        ("ABC", "ABD", "ABF", "ABG", "ABT", "ABY", "ABZ", "ABW", "ABE"))]


class ChallengeTests(unittest.TestCase):
    def test_transitive_formulae_reverse_near_copies_and_validation_priority(self):
        rows = [parent(1, "ABCDEF Q"), parent(2, "ZYXFEDCBA"), parent(3, "ZYXFEDCBZ", train=False),
                parent(4, "ZYXFEDCBX", train=False), parent(5, "1234"), parent(6, "567")]
        fit, held, info = challenge._screen({"indus":rows}, "indus", "full")
        self.assertEqual([r["group"] for r in fit], ["indus:T 5", "indus:T 6"])
        self.assertEqual([r["group"] for r in held], ["indus:T 3"])
        self.assertEqual(info["multi_parent_families"], [[r["group"] for r in rows[:4]]])
        rows[0] = parent(1, "ABC DEFX")
        self.assertEqual(len(challenge._families("indus", rows)), 4)
        aliases = [parent("1a", "ZWI", name="linear-a"), parent("01b", "Q", train=False, name="linear-a")]
        self.assertEqual(len(challenge._families("linear-a", aliases)), 1)

    def test_piece_index_keeps_short_long_and_edited_neighbours(self):
        rng = np.random.default_rng(123)
        rows = []
        for length in (1, 3, 4, 5, 9, 10, 19, 20, 36, 48):
            seq = "".join(rng.choice(list("ABCDEFGH"), size=length))
            rows += [parent(len(rows)+i, " ".join(s), train=i>0) for i,s in enumerate(
                (seq, seq[::-1], seq[1:]+"Z", seq[:2] + "K" + seq[2:]))]
        groups = challenge._families("indus", rows)
        lookup = {g:i for i,family in enumerate(groups) for g in family}
        for a,b in combinations(rows, 2):
            x, y = tuple(a["tokens"]), tuple(b["tokens"])
            if challenge._near(x,y) or challenge._near(x,y[::-1]):
                self.assertEqual(lookup[a["group"]], lookup[b["group"]])

    def test_arm_independent_shuffle_boundaries_and_codes(self):
        rows = [parent(1, "ABCD EFG"), parent(2, "JKL M", train=False)]
        saved = deepcopy(rows)
        fit, held, labels = challenge._opaque(rows[:1], rows[1:])
        self.assertEqual(set(labels.values()), set("ABCDEFG"))
        self.assertNotIn("meta", fit[0])
        self.assertTrue(set(held[0]["tokens"]).isdisjoint(labels))
        scrambled = challenge._alter(rows, "scrambled")
        self.assertEqual(scrambled[1:], challenge._alter(rows[1:], "scrambled"))
        self.assertEqual([Counter(r) for r in rows[0]["sequences"]], [Counter(r) for r in scrambled[0]["sequences"]])
        self.assertEqual(challenge._alter(rows, "rotated")[0]["sequences"], [list("BCDA"),list("FGE")])
        self.assertEqual(rows,saved)

    def test_all_scripts_independent_and_null_reported(self):
        data = {name:script(name) for name in challenge.SCRIPTS}
        with tempfile.TemporaryDirectory() as tmp:
            rows = challenge.run("P96", data, "full", "cpu", Path(tmp))
            self.assertEqual(len(rows), 15)
            self.assertTrue(all(row["n"]==3 and row["status"]=="COMPLETE" for row in rows))
            study = json.loads((Path(tmp)/"p96.json").read_text())
            for name, evidence in study["scripts"].items():
                self.assertIn("passes", evidence["scrambled"])
                self.assertEqual(evidence["ordered"]["hit_parents"], 3)
                for p in evidence["ordered"]["patterns"]:
                    witnessed = p["training_parents"] + p["validation_parents"]
                    self.assertTrue(all(g.startswith(name + ":") for g in witnessed))

    def test_reserved_reuse_and_sparse_data(self):
        rows = script("indus")
        for bad in (dict(rows[-1],split="test"),dict(rows[-1],group="indus:T 1"),
                    dict(rows[-1],ordered=False),dict(rows[-1],group="linear-a:T 8")):
            with self.assertRaises(ValueError):
                challenge._families("indus", rows[:-1]+[bad])
        metrics, evidence = challenge._study({"indus":rows[:7]},"indus","full","cpu",9)
        self.assertEqual(evidence["status"], "BLOCKED_DATA")
        self.assertTrue(all(m["value"] is None for m in metrics))
