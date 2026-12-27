import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pictoglyphml.experiments.pg_translation_research import metadata_gate as gate


def fixture():
    words = ["father", "mother", "son"]
    rows = []
    for i in range(15):
        profile = dict(period="", locality="abc"[i % 3], material="", document_type="")
        rows.append((str(i), f"id{i}", "αβγ"[i % 3] * (1+i), words[i % 3], profile))
    train = rows[:12] + [("0", "alias", *rows[0][2:])]
    return train, rows[12:]


class MetadataGateTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_no_shared_group_and_insufficient_calibration(self):
        train, held = fixture()
        with self.assertRaisesRegex(ValueError, "Shared"):
            gate._language("en", train, [train[0], *held], "cpu", None)
        blocked = gate._language("en", train[:2], held, "cpu", None)
        self.assertEqual(blocked[0]["status"], "BLOCKED_DATA")

    def test_aliases_stay_together_and_held_answers_cannot_change_weights(self):
        train, held = fixture()
        changed = [(group, key, greek, held[(i+1) % len(held)][3], profile)
                   for i, (group, key, greek, _, profile) in enumerate(held)]
        trials = []
        for queries in (held, changed):
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                rows = gate._language("en", train, queries, "cpu", root)
                fit = json.loads((root / "gate-en-fit.jsonl").read_text())
                cases = [json.loads(line) for line in (root / "gate-en-decisions.jsonl").read_text().splitlines()]
                trials.append((fit, [{key: (v["text_weight"], v["winners"]) for key, v in case["methods"].items()}
                                     for case in cases]))
                self.assertEqual({r["method"] for r in rows},
                                 {"text_only", "metadata_only", "equal", "constant", "adaptive", "rotated_gate"})
                self.assertEqual({r["metric"] for r in rows}, {"mrr", "top1"})
                self.assertEqual({r["n"] for r in rows}, {3})
                self.assertEqual(len({r["eval_sha256"] for r in rows}), 1)
                self.assertEqual(len({c["methods"]["constant"]["text_weight"] for c in cases}), 1)
                for case in cases:
                    self.assertEqual(case["methods"]["equal"]["metadata_weight"], .5)
                    for method in case["methods"].values():
                        self.assertAlmostEqual(method["metadata_weight"] + method["text_weight"], 1)
                self.assertCountEqual([g for fold in fit["folds"] for g in fold["calibration"]], {r[0] for r in train})
                for fold in fit["folds"]:
                    self.assertFalse(set(fold["calibration"]) & set(fold["fit"]))
                    self.assertEqual(set(fold["calibration"] + fold["fit"]), {r[0] for r in train})
        self.assertEqual(trials[0], trials[1])

    def test_all_unknowns_contribute_no_discriminating_vote(self):
        train, _ = fixture()
        values, x = gate._inputs(train, ["ζ"], [dict.fromkeys(gate.context.FIELDS, "")], ["new", "words"], "cpu")
        np.testing.assert_array_equal(values, np.zeros((1, 2, 2)))
        np.testing.assert_array_equal(x[0, 1:], 0.)
