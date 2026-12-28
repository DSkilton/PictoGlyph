import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pictoglyphml.experiments.pg_full_library import transfer


def labelled():
    rng = np.random.default_rng(83)
    names = {"beta": "Second", "alpha": "First"}
    info = dict(names=names, tokens={k: ["one", "two"] for k in names})
    splits = {}
    for part, n in (("train", 6), ("calibration", 4), ("validation", 4)):
        splits[part] = {k: (rng.integers(0, 255, (n, 576), dtype=np.uint8), np.arange(n) % 2) for k in names}
    splits["validation"]["alpha"][1][-1] = -1
    return splits, info


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.splits, self.info = labelled()
        x = np.random.default_rng(9).integers(0, 255, (13, 576), dtype=np.uint8)
        np.save(self.root/"pool.npy", x)
        self.pool = np.load(self.root/"pool.npy", mmap_mode="r", allow_pickle=False)
        self.stage = self.root/"stage"
        self.resume = self.root/"resume"

    def fit(self, name, *, passes=1, epochs=1, stage=None, resume=None):
        return transfer.run(name, self.pool, self.splits, self.info, stage or self.stage, "cpu",
                            passes=passes, epochs=epochs, resume_dir=resume)

    @patch.object(transfer, "WINDOW", 5)
    def test_each_index_once_and_exact_resume_suffix_including_tail(self):
        for epoch in range(3):
            windows = list(transfer._windows(13, 119, epoch, 0))
            visited = [i+offset for _, offset, order in windows for i in order]
            self.assertEqual(sorted(visited), list(range(13)))
            resumed = list(transfer._windows(13, 119, epoch, 1))
            for before, after in zip(windows[1:], resumed, strict=True):
                self.assertEqual(before[:2], after[:2])
                np.testing.assert_array_equal(before[2], after[2])

    def test_all_architectures_and_library_ranking(self):
        for name in transfer.ARCHES:
            with self.subTest(architecture=name):
                stage = self.root / name
                result = self.fit(name, stage=stage)
                self.assertEqual(result["order"], ["beta", "alpha"])
                self.assertEqual(result["n"], 8)
                self.assertEqual(result["n_train"], 12)
                self.assertEqual(result["diagnostics"]["unseen"], 1)
                self.assertEqual(result["exposures"], 13)
                self.assertEqual(len(result["denoising_loss"]), 1)
                self.assertLessEqual(result["top3"], 7/8)
                self.assertLessEqual(result["top1"], result["top3"])
                self.assertEqual(result, json.loads((stage / "metrics.json").read_bytes()))
                pool = self.pool.copy()
                batch, = list(transfer.score_pool(stage, pool))
                self.assertEqual(set(batch), set(result["methods"]) - {"known"})
                for method, (labels, confidence) in batch.items():
                    self.assertEqual(labels.dtype, np.int32)
                    self.assertEqual(confidence.dtype, np.float32)
                    p = transfer.infer(stage, pool, method=method)
                    self.assertEqual(p.shape, (13, 4))
                    np.testing.assert_allclose(p.sum(1), 1., atol=1e-6)
                    np.testing.assert_array_equal(labels, p.argmax(1))
                    np.testing.assert_allclose(confidence, p.max(1), atol=1e-6)
                if name == "cnn":
                    self.assertEqual(np.load(stage/"gallery.npy").shape, (12,128))
                    self.assertNotEqual(result["chosen"], "known")
                    self.assertEqual(result["backbone"], "shared")
                    base = result["metrics"]["scratch"]["top1"]
                    for row in result["metrics"].values():
                        self.assertAlmostEqual(row["top1"] - base, (row["fixed"] - row["broken"])/8)

    def test_sequential_batches_and_supervised_control(self):
        self.pool = None
        result = self.fit("gru", passes=0)
        self.assertEqual((result["n_unlabelled"],result["exposures"]), (0,0))
        self.assertEqual(result["denoising_loss"], [])
        samples = np.random.default_rng(7).integers(0, 255, (515,576), dtype=np.uint8)
        scores = list(transfer.score_pool(self.stage, samples))
        self.assertEqual([len(block["shared"][0]) for block in scores], [512,3])
        direct = transfer.infer(self.stage, samples)
        np.testing.assert_array_equal(np.concatenate([block["shared"][0] for block in scores]), direct.argmax(1))
        with self.assertRaises(ValueError):
            transfer.infer(self.stage, samples, method="known")

    def interrupt(self, name, phase):
        save = transfer._Progress.save
        def interrupted(checkpoint, cursor, *args, **kwargs):
            save(checkpoint, cursor, *args, **kwargs)
            if cursor["phase"] == phase:
                raise InterruptedError("simulated")
        with patch.object(transfer._Progress, "save", interrupted), self.assertRaises(InterruptedError):
            self.fit(name, passes=2, epochs=2, resume=self.resume)

    @patch.object(transfer, "WINDOW", 5)
    def test_mid_pass_and_supervised_resume_have_identical_weights(self):
        expected = self.fit("bigru", passes=2, epochs=2, stage=self.root/"baseline")
        self.interrupt("bigru", "denoise")
        record = json.loads((self.resume / "progress.json").read_bytes())
        self.assertGreater(record["cursor"]["exposures"],0)
        self.assertLess(record["cursor"]["exposures"],13)
        self.interrupt("bigru", "supervised")
        actual = self.fit("bigru", passes=2, epochs=2, resume=self.resume)
        self.assertEqual(actual, expected)
        self.assertEqual(actual["exposures"], 26)
        self.assertEqual(len(actual["denoising_loss"]), 2)
        first, second = [torch.load(folder/"model.pt", weights_only=True) for folder in (self.root/"baseline", self.stage)]
        for key, tensor in first["shared"].items():
            self.assertTrue(torch.equal(tensor, second["shared"][key]))

    def test_resume_rejects_changed_panel_or_corruption(self):
        self.interrupt("gru", "denoise")
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.fit("gru", passes=2, epochs=3, resume=self.resume)
        self.splits["train"]["beta"][0][0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.fit("gru", passes=2, epochs=2, resume=self.resume)
        index = json.loads((self.resume / "progress.json").read_bytes())
        (self.resume / f"state-{index['slot']}.pt").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.fit("gru", passes=2, epochs=2, resume=self.resume)

    def test_held_relabelling_and_duplicate_rejection(self):
        self.fit("residual")
        for x, y in self.splits["validation"].values():
            y[:] = -1
        other = self.root/"other"
        new = self.fit("residual", stage=other)
        self.assertEqual(new["top3"], 0.)
        x = self.pool.copy()
        np.testing.assert_array_equal(transfer.infer(self.stage, x), transfer.infer(other, x))
        for part in ("calibration", "validation"):
            self.pool = self.splits[part]["beta"][0]
            with self.assertRaisesRegex(ValueError, "Library contains"):
                self.fit("residual", stage=self.root/"invalid")
        self.info["reserved_test_evaluated"] = True
        with self.assertRaisesRegex(ValueError, "development"):
            self.fit("gru", stage=self.root/"invalid")
