import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import torch

from pictoglyphml.experiments.pg_image_library import model


def dataset():
    rng = np.random.default_rng(123)
    keys = ("omega", "delta", "alpha")
    info = dict(names={k:k.title() for k in keys}, tokens={k:[str(i) for i in range(n)] for k,n in zip(keys, (3,2,4))})
    splits = {}
    for split, repeats in (("train", 5), ("calibration", 2), ("validation", 2)):
        samples = {}
        for i, key in enumerate(keys):
            labels = np.repeat(np.arange(len(info["tokens"][key])), repeats)
            tiles = rng.integers(0, 32, (len(labels), 24, 24), dtype=np.uint8)
            for j, label in enumerate(labels):
                tiles[j, 3+5*i:6+5*i, 4*label:4*label+5] = 240
            samples[key] = tiles.reshape(-1, 576), labels
        splits[split] = samples
    splits["validation"]["omega"][1][-1] = -1
    return splits, info


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.stage = Path(cls.tmp.name)
        cls.splits, cls.info = dataset()
        cls.unlabelled = np.random.default_rng(8).integers(0, 255, size=(4, 576), dtype=np.uint8)
        cls.data = model.fit(cls.splits, cls.info, "cpu", cls.stage, epochs=2, unlabelled=cls.unlabelled)

    def test_accounting_and_pairing(self):
        data = self.data
        self.assertEqual(data["diagnostics"]["unseen"], 1)
        self.assertEqual(data["n_unlabelled"], 4)
        self.assertEqual(data["order"], ["omega", "delta", "alpha"])
        self.assertNotEqual(data["chosen"], "known")
        baseline = data["metrics"]["scratch"]["top1"]
        for row in data["metrics"].values():
            self.assertEqual(row["n"], 18)
            self.assertLessEqual(row["top3"], 17/18)
            self.assertGreaterEqual(row["top3"], row["top1"])
            self.assertAlmostEqual(row["top1"] - baseline, (row["fixed"]-row["broken"])/18)
            self.assertAlmostEqual(row["equal_script_top1"], np.mean([v["top1"] for v in row["by_script"].values()]))

    def test_validation_answers_cannot_change_fit(self):
        splits, info = dataset()
        for x,y in splits["validation"].values():
            y[:] = -1
        with tempfile.TemporaryDirectory() as saved:
            data = model.fit(splits, info, "cpu", Path(saved), epochs=2, unlabelled=self.unlabelled)
            self.assertEqual(data["calibration"], self.data["calibration"])
            self.assertEqual((Path(saved)/"model.json").read_bytes(), (self.stage/"model.json").read_bytes())
            self.assertTrue(all(row["top1"] == 0 for row in data["metrics"].values()))

    def test_gallery_and_checkpoint_replay(self):
        images = np.concatenate([x for x, _ in self.splits["train"].values()])
        probs, z, router = model.infer(self.stage, images, method="chosen")
        np.testing.assert_allclose(z, np.load(self.stage/"gallery.npy"), atol=1e-6)
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(router.sum(1), 1, atol=1e-6)
        answers = model.predict(self.stage, images[:2], method="known", script="delta", topk=5)
        for answer in answers:
            self.assertEqual([v["script"] for v in answer["candidates"]], ["delta", "delta"])
            self.assertAlmostEqual(answer["neighbours"][0]["score"], 1., places=5)
        with self.assertRaises(ValueError):
            model.infer(self.stage, images, method="known")

    def test_held_images_cannot_enter_extra_denoising_pool(self):
        for part in ("calibration", "validation"):
            with self.assertRaisesRegex(ValueError, "unlabelled tile"):
                model.fit(self.splits, self.info, "cpu", self.stage, unlabelled=self.splits[part]["alpha"][0][:1])

    def test_illegal_partitions_and_vocabularies(self):
        with self.assertRaises(ValueError):
            model.fit({**self.splits, "reserved": {}}, self.info, "cpu", self.stage)
        with self.assertRaises(ValueError):
            model.fit(self.splits, {**self.info, "reserved_test_evaluated": True}, "cpu", self.stage)
        splits, info = dataset()
        splits["train"]["omega"][1][0] = -1
        with self.assertRaises(ValueError):
            model.fit(splits, info, "cpu", self.stage)
        with self.assertRaises(ValueError):
            model.fit(self.splits, info, "cpu", self.stage, epochs=0)

    @unittest.skipUnless(shutil.which("node"), "Node required to replay browser export")
    def test_portable_probabilities(self):
        js = Path(model.__file__).with_suffix(".js").read_text()
        tile = self.splits["validation"]["omega"][0][:1]
        request = dict(tiles=tile[0].tolist(), methods=[*model.METHODS,"chosen"])
        script = js + """
const data = JSON.parse(require('fs').readFileSync('model.json','utf8'));
const q = JSON.parse(require('fs').readFileSync(0,'utf8'));
const response = q.methods.map(k => pgInfer(data,new Uint8Array(q.tiles),k,'omega'));
console.log(JSON.stringify(response));
"""
        output = subprocess.check_output(["node", "-e", script], cwd=self.stage, text=True, input=json.dumps(request))
        for method, exported in zip(request["methods"], json.loads(output), strict=True):
            expected = model.infer(self.stage, tile, method=method, script="omega")
            for key, array in zip(("probs","embedding","scripts"), expected):
                np.testing.assert_allclose(exported[key], array[0], atol=2e-5)
