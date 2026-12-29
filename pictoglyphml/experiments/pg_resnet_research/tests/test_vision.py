from copy import deepcopy
import csv
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pictoglyphml.experiments.pg_full_library import pool, transfer
from pictoglyphml.experiments.pg_image_library import cohort
from pictoglyphml.experiments.pg_image_library.tests import test_additional, test_cohort
from pictoglyphml.experiments.pg_resnet_research import vision


def fixtures():
    rng = np.random.default_rng(93)
    names = {"other": "Other", "litterarum": "Latin"}
    info = dict(names=names, tokens={k: ["first", "second"] for k in names}, records={})
    splits = {}
    for part, n in (("train", 8), ("calibration", 6), ("validation", 6)):
        splits[part] = {key: (rng.integers(0, 255, (n, 576), dtype=np.uint8), np.arange(n) % 2) for key in names}
        info["records"][part] = {"litterarum": [dict(parent=part, sequence="line", position=i) for i in range(n)]}
    splits["validation"]["litterarum"][1][-1] = -1
    return splits, info


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.splits, self.info = fixtures()

    def test_order_is_local_and_does_not_bridge_gaps_or_mix_parents(self):
        rows = self.info["records"]["validation"]["litterarum"]
        rows[2]["position"] = 9
        rows[4]["sequence"] = "other"
        order = list(self.info["names"])
        paired = vision._ordered(self.splits, self.info, order)
        self.assertEqual(paired["validation"].tolist(), [[7, 6]])
        rows[2]["parent"] = "train"
        with self.assertRaisesRegex(ValueError, "crosses"):
            vision._ordered(self.splits, self.info, order)
        self.info.pop("records")
        self.assertFalse(len(vision._ordered(self.splits, self.info, order)["validation"]))

    def test_restore_matches_latin_panel_after_held_filter(self):
        subset = deepcopy(self.splits)
        x, y = subset["train"]["litterarum"]
        x[1] = subset["validation"]["other"][0][0]
        keep = np.arange(len(y)) != 1
        self.splits["train"]["litterarum"] = x[keep], y[keep]
        pool = {k: self.info[k] for k in ("names", "tokens")}
        with patch.object(vision.additional, "load", return_value=(subset, self.info)):
            info = vision.restore_latin(self.splits, pool, self.root)
            self.assertEqual([r["position"] for r in info["records"]["train"]["litterarum"]], [0, 2, 3, 4, 5, 6, 7])
            self.assertNotIn("records", pool)
            self.splits["train"]["litterarum"][0][0, 0] ^= 1
            with self.assertRaisesRegex(ValueError, "no longer matches"):
                vision.restore_latin(self.splits, pool, self.root)

    @unittest.skipUnless(find_spec("yaml"), "Litterarum archives require PyYAML")
    def test_restore_from_archives_after_cohort_load_and_storage(self):
        test_additional.AdditionalTests.latin(self)
        raw, _ = vision.additional.load(self.root, self.root, ["litterarum"])
        background = test_cohort.sample_panel(("other",))
        background[0]["validation"]["other"][0][0] = raw["train"]["litterarum"][0][0]
        background[0]["validation"]["other"][0][1] = raw["calibration"]["litterarum"][0][0]
        background[0]["calibration"]["other"][0][2] = raw["train"]["litterarum"][0][2]
        with patch.object(cohort, "background", return_value=background):
            splits, info = cohort.load(self.root, self.root, ["litterarum"], None, "all")
        self.assertGreaterEqual(info["duplicate_tiles_removed"]["train"]["litterarum"], 2)
        self.assertGreaterEqual(info["duplicate_tiles_removed"]["calibration"]["litterarum"], 1)
        pool.store_labels(self.root, splits, info)
        recovered, meta = pool.load_labels(self.root)
        restored = vision.restore_latin(recovered, meta, self.root)
        for part in cohort.SPLITS:
            self.assertEqual(restored["records"][part]["litterarum"], info["records"][part]["litterarum"])
        restored["records"]["train"]["other"] = info["records"]["train"]["other"]
        for arm in ("selected", "full"):
            replay = cohort.subset(recovered, restored, arm)
            expected = cohort.subset(splits, info, arm)
            for part in cohort.SPLITS:
                actual = vision._ordered(*replay, info["names"])[part]
                target = vision._ordered(*expected, info["names"])[part]
                np.testing.assert_array_equal(actual, target)

    def test_shuffle_preserves_predecessors_without_self_links_or_unchanged_pairs(self):
        pairs = vision._ordered(self.splits, self.info, self.info["names"])["validation"]
        other = vision._shuffled(pairs, 432)
        self.assertEqual(sorted(other), sorted(pairs[:, 1]))
        self.assertTrue((other[:, None] != pairs).all())
        self.assertIsNone(vision._shuffled(pairs[:1], 432))

    def test_previous_prediction_rescores_supported_edges_only(self):
        p = np.array([[.51, .49, 0.], [.51, .49, 0.]])
        edges = vision._transitions([[1, 0], [3, 2]], [0, 1, 0, 1])
        q, used = vision._adjust(p, [0, 1], edges, 1.)
        self.assertEqual(used.tolist(), [True, False])
        self.assertEqual(vision._top(q).tolist(), [[1, 0, -2], [0, 1, -2]])
        np.testing.assert_allclose(q.sum(1), 1.)
        np.testing.assert_array_equal(vision._adjust(p, [0, 1], edges, 0.)[0], p)
        self.assertEqual(vision._top(np.array([[.5, .5, 0.]])).tolist(), [[0, 1, -2]])

    def test_frozen_resnet_and_no_validation_leakage(self):
        model = self.root/"backbone"
        saved = transfer.run("resnet18", None, self.splits, self.info, model, "cpu", passes=0, epochs=1)
        first, second = self.root/"a", self.root/"b"
        first.mkdir()
        second.mkdir()
        out = vision.run(model, self.splits, self.info, first, "cpu", seed=93)
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["context_status"], "COMPLETE")
        self.assertEqual(out["rows"][0]["top1"], saved["top1"])
        self.assertNotIn("known", out["calibration"]["equal_script_top1"])
        self.assertAlmostEqual(sum(out["calibration"]["weights"].values()), 1.)
        self.assertEqual(len([r for r in out["rows"] if r["phase"] == "P137"]), 10)
        for row in out["rows"]:
            self.assertAlmostEqual(row["top1"]-row["control_top1"], (row["fixed"]-row["broken"])/row["n"])
            self.assertLessEqual(row["top1"], row["top3"])
            self.assertLessEqual(row["top3"], 1-row["unseen"]/row["n"]+1e-9)
            if row["phase"] == "P137":
                self.assertEqual(row["n"], 5)
        x, _ = self.splits["validation"]["litterarum"]
        pred = vision.predict(first, x[1:], previous=x[:-1], topk=2)
        with (first/"decisions.csv").open() as f:
            decisions = list(csv.DictReader(f))[-5:]
        for result, row in zip(pred, decisions, strict=True):
            candidate = result["candidates"][0]
            idx = list(self.info["names"]).index(candidate["script"])*2 + self.info["tokens"][candidate["script"]].index(candidate["token"])
            self.assertEqual(idx, int(row["ordered-clean-ordered"]))
            self.assertEqual(result["abstain"], row["retained"] == "0")
        for _, labels in self.splits["validation"].values():
            labels.fill(-1)
        again = vision.run(model, self.splits, self.info, second, "cpu", seed=93)
        self.assertTrue(all(r["top3"] == 0. for r in again["rows"]))
        self.assertEqual(out["calibration"], again["calibration"])
        self.assertEqual(vision.predict(second, x[1:], previous=x[:-1], topk=2), pred)

    def test_reject_test_overwrite_and_misaligned_inference(self):
        with self.assertRaisesRegex(ValueError, "development"):
            vision.run(self.root, self.splits, dict(self.info, reserved_test_evaluated=True), self.root, "cpu", seed=1)
        (self.root/"used").touch()
        with self.assertRaisesRegex(ValueError, "fresh"):
            vision.run(self.root, self.splits, self.info, self.root, "cpu", seed=1)
        x = self.splits["train"]["other"][0]
        with self.assertRaisesRegex(ValueError, "one preceding"):
            vision.predict(self.root, x, previous=x[:1])
