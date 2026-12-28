from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from pictoglyphml.experiments.pg_extended_research.common import sha
from pictoglyphml.experiments.pg_pattern_research import memory


def parent(i, sequence, old=True, train=True):
    return dict(group=f"linear-a:T {i}", split="train" if train else "validation",
                ordered=True, sequences=[list(sequence)], tokens=list(sequence),
                meta=dict(site=memory.SITE if old else "khania"))


def fixture():
    return [parent(0, "ABCDE"), parent(1, "AFCH"), parent(2, "ADCE", False), parent(3, "GFCE", False),
            parent(4, "AUC", True, False), parent(5, "GXC", False, False)]


class MemoryTests(unittest.TestCase):
    def test_screen_protects_aliases_duplicate_families_and_boundaries(self):
        h = parent(1, "ABCDE", train=False)
        for item in (parent(2, "ABCDE"), parent(3, "EDCBA"), parent(4, "ABCDW"), parent(5, "WDCBA")):
            self.assertEqual(memory._screen([item], [h])[0], [])
        near = parent(4, "ABCDW")
        train = [near, parent(7, "ABCWW")]
        self.assertEqual(memory._screen(train, [h])[0], [])
        alias = dict(parent(2, "JYZT"), group="linear-a:T01a")
        for bad in (alias, dict(near, split="test"), dict(near, ordered=False), dict(near, tokens=["X"])):
            with self.assertRaises(ValueError):
                memory._screen([bad], [h])
        short = dict(near, sequences=[list("AB"), list("CDW")])
        self.assertEqual(memory._cases([short]), [(near["group"], 1, 1, "C", "W", "D")])
        other = dict(near, meta=dict(site=None))
        self.assertEqual(memory._screen([other], [parent(8, "JKLM", train=False)])[1], [])

    def test_masked_target_does_not_vote_and_unseen_signs_miss(self):
        bank = {("a", "c"): {"earlier": [(0, 1, "a")]}}
        model = (["a", "c"], torch.zeros((5, 2), dtype=torch.float64))
        models = {k: model for k in ("checkpoint", "fresh", "pooled", "frozen_parent")}
        cases = [("g", 0, 1, "a", "c", x) for x in ("a", "unseen")]
        rows = memory._predict(models, bank, cases, "cpu")
        self.assertEqual(rows[0]["predictions"], rows[1]["predictions"])
        self.assertEqual(rows[0]["predictions"]["fresh"], ["a", "c"])
        self.assertEqual(rows[0]["predictions"]["both"], ["a"])
        self.assertEqual(list(memory._metrics("new", rows, 1, 1, None))[0]["value"], .25)
        with self.assertRaises(ValueError):
            memory._predict(models, bank, [("earlier", 0, 1, "a", "c", "a")], "cpu")

    def test_separate_lineage_and_tamper_guards(self):
        cases = memory._cases(fixture()[:2])
        model = memory._fit(cases, np.array([[1, 2]]), "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            saved, _ = memory._memory(stage, cases, model, "cpu")
            self.assertTrue(torch.equal(saved[1], model[1]))
            weights, index = stage / "p97-parent.npz", stage / "p97-memory.json"
            digests = sha(weights), sha(index)
            with self.assertRaisesRegex(ValueError, "lineage"):
                memory._reload(stage, cases[:-1], *digests, "cpu")
            memory._store(weights, model, "wrong lineage")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                memory._reload(stage, cases, sha(weights), sha(index), "cpu")
            index.write_text("{}")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                memory._reload(stage, cases, sha(weights), digests[1], "cpu")

    def test_disjoint_fit_and_saved_queries(self):
        rows = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            metrics = memory.run("P97", {"linear-a": rows}, "full", "cpu", stage)
            self.assertEqual(len(metrics), 24)
            self.assertEqual(len({r["eval_sha256"] for r in metrics}), 2)
            self.assertTrue(all(r["status"] == "COMPLETE" for r in metrics))
            audit = [json.loads(line) for line in (stage / "p97-predictions.jsonl").read_text().splitlines()]
            self.assertEqual(len(audit), 2)
            self.assertTrue(audit[0]["sources"])
            self.assertFalse(audit[1]["sources"])
            self.assertEqual(audit[1]["predictions"]["both"], audit[1]["predictions"]["checkpoint"])
            record = json.loads((stage / "p97.json").read_bytes())
            self.assertEqual(set(record["old_parents"]), {rows[0]["group"], rows[1]["group"]})
            self.assertEqual(set(record["new_parents"]), {rows[2]["group"], rows[3]["group"]})
            for name, digest in record["artifacts"].items():
                self.assertEqual(sha(stage / name), digest)
            for name in ("fresh", "pooled", "parent", "checkpoint"):
                with np.load(stage / f"p97-{name}.npz", allow_pickle=False) as model:
                    self.assertFalse({"U", "X"}.intersection(model["vocabulary"]))
            changed = deepcopy(rows)
            changed[-1] = parent(5, "GBC", False, False)
            again = stage / "repeat"
            again.mkdir()
            memory.run("P97", {"linear-a": changed}, "full", "cpu", again)
            altered = [json.loads(line) for line in (again / "p97-predictions.jsonl").read_text().splitlines()]
            self.assertEqual(altered[-1]["predictions"], audit[-1]["predictions"])
            self.assertEqual(sha(stage / "p97-parent.npz"), sha(again / "p97-parent.npz"))

    def test_block_on_insufficient_training_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = memory.run("P97", {"linear-a": fixture()[1:]}, "full", "cpu", Path(tmp))
            self.assertTrue(rows and all(r["status"] == "BLOCKED_DATA" and r["value"] is None for r in rows))
            self.assertFalse((Path(tmp) / "p97-parent.npz").exists())

    def test_read_only_query_replays_sealed_training_bank(self):
        from pictoglyphml.experiments.pg_pattern_research import recall
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            rows = fixture()
            memory.run("P97", {"linear-a":rows}, "full", "cpu", stage)
            checks = json.loads((stage/"p97.json").read_text())["artifacts"]
            args = stage,checks,memory._cases(rows[:2]),memory._cases(rows[2:4])
            got = recall.lookup(*args,"A","C")
            example = json.loads((stage/"p97-predictions.jsonl").read_text().splitlines()[0])
            self.assertEqual(example["predictions"],got["predictions"])
            self.assertEqual(sorted(got["witnesses"]),example["sources"])
            self.assertEqual(recall.lookup(*args,"?","!")["predictions"],{})
            (stage/"p97-pooled.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                recall.lookup(*args,"A","C")
