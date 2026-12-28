import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import torch

from pictoglyphml.experiments.pg_image_library import model, portable, residual


def panel():
    rng = np.random.default_rng(7)
    names = dict(beta="B", alpha="A")
    info = dict(names=names, tokens={k: ["1", "2", "3"] for k in names})
    splits = {}
    for part, repeat in (("train", 7), ("calibration", 2), ("validation", 2)):
        splits[part] = {}
        for i, key in enumerate(names):
            labels = np.repeat(np.arange(3), repeat)
            tiles = rng.integers(0, 50, (len(labels), 24, 24), dtype=np.uint8)
            for j, label in enumerate(labels):
                tiles[j, 3+i*6:7+i*6, 2+label*4:6+label*4] = 240
            splits[part][key] = tiles.reshape(-1, 576), labels
    splits["validation"]["alpha"][1][-1] = -1
    return splits, info


class ResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.stage = Path(cls.tmp.name)
        cls.splits, cls.info = panel()
        cls.metrics = model.fit(cls.splits, cls.info, "cpu", cls.stage, epochs=1)
        cls.result = residual.fit(cls.splits, cls.info, "cpu", cls.stage, epochs=1)

    def copied(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        target = Path(folder.name)
        for name in ("metrics.json", "model.pt"):
            shutil.copyfile(self.stage/name, target/name)
        return target

    def test_scratch_pairing_and_reload(self):
        result = self.result
        self.assertEqual(json.loads((self.stage / "residual.json").read_bytes()), result)
        self.assertEqual(result["n"], 12)
        self.assertEqual(list(result["by_script"]), ["beta", "alpha"])
        self.assertAlmostEqual(result["equal_script_top1"], result["top1"])
        self.assertLessEqual(result["top3"], 11/12)
        self.assertGreaterEqual(result["top3"], result["top1"])
        panels = self.splits["validation"].values()
        x = np.concatenate([tiles for tiles, _ in panels])
        y = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, -1])
        original = model.infer(self.stage, x, method="scratch")[0].argmax(1) == y
        scores = residual.infer(self.stage, x)
        self.assertEqual(scores.shape, (12, 6))
        np.testing.assert_allclose(scores.sum(1), 1., atol=1e-6)
        hits = scores.argmax(1) == y
        self.assertEqual(result["fixed"], int((hits & ~original).sum()))
        self.assertEqual(result["broken"], int((original & ~hits).sum()))
        self.assertAlmostEqual(result["gain_pp"], 100 * (hits.mean() - original.mean()))
        self.assertAlmostEqual(result["top1"], hits.mean())

    def test_held_targets_never_change_parameters_or_vocabulary(self):
        stage = self.copied()
        splits, info = panel()
        for part in ("validation", "calibration"):
            for _, y in splits[part].values():
                y[:] = -1
        result = residual.fit(splits, info, "cpu", stage, epochs=1)
        self.assertEqual(result["top3"], 0.)
        first, second = (torch.load(p/"residual.pt", weights_only=True) for p in (self.stage, stage))
        self.assertEqual(first["order"], second["order"])
        self.assertEqual(first["tokens"], second["tokens"])
        for k, tensor in first["model"].items():
            self.assertTrue(torch.equal(tensor, second["model"][k]))

    def test_mismatches_rejected(self):
        with self.assertRaisesRegex(ValueError, "already exists"):
            residual.fit(self.splits, self.info, "cpu", self.stage, epochs=1)
        stage = self.copied()
        for args in (dict(epochs=2), dict(epochs=1, seed=120)):
            with self.assertRaisesRegex(ValueError, "original"):
                residual.fit(self.splits, self.info, "cpu", stage, **args)
        with self.assertRaisesRegex(ValueError, "development"):
            residual.fit({**self.splits, "test": {}}, self.info, "cpu", stage, epochs=1)
        splits, info = panel()
        info["tokens"]["beta"].reverse()
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            residual.fit(splits, info, "cpu", stage, epochs=1)
        (stage/"metrics.json").write_text(json.dumps({**self.metrics, "n_train": 3}))
        with self.assertRaisesRegex(ValueError, "scratch model"):
            residual.fit(self.splits, self.info, "cpu", stage, epochs=1)

    def test_resnet18_independent_weights_and_grayscale_stages(self):
        net = residual.ResNet18Reader(6, 2)
        blocks = [m for m in net.encoder if isinstance(m, residual.ResidualBlock)]
        self.assertEqual([b.path[0].out_channels for b in blocks], [64, 64, 128, 128, 256, 256, 512, 512])
        self.assertEqual([b.path[0].stride[0] for b in blocks], [1, 1, 2, 1, 2, 1, 2, 1])
        self.assertEqual(net.encoder[0].weight.shape, (64, 1, 3, 3))
        self.assertEqual(net.sign.in_features, 512)
        del net
        stage = self.copied()
        result = residual.fit(self.splits, self.info, "cpu", stage, epochs=1, resnet18=True)
        self.assertFalse((stage / "residual.pt").exists())
        self.assertTrue((stage / "resnet18.pt").is_file())
        self.assertEqual(json.loads((stage / "resnet18.json").read_bytes()), result)
        x = np.concatenate([images for images, _ in self.splits["validation"].values()])
        p = residual.infer(stage, x, resnet18=True)
        self.assertEqual(p.shape, (12, 6))
        np.testing.assert_allclose(p.sum(1), 1., atol=1e-6)
        self.assertAlmostEqual(result["gain_pp"], 100*(result["top1"]-self.metrics["metrics"]["scratch"]["top1"]))

    @unittest.skipUnless(shutil.which("node"), "Node required to replay the residual browser export")
    def test_portable_compact_probabilities(self):
        x = np.concatenate([tiles for tiles, _ in self.splits["validation"].values()])
        data = portable.export(self.stage)
        self.assertEqual(data["order"], list(self.info["names"]))
        self.assertEqual(data["tokens"], self.info["tokens"])
        program = Path(residual.__file__).with_suffix(".js").read_text() + """
const request = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const scores = request.tiles.map(tile => pgResidual(request.data, new Uint8Array(tile)));
console.log(JSON.stringify(scores));
"""
        request = json.dumps(dict(data=data, tiles=x.tolist())).encode()
        received = json.loads(subprocess.check_output(["node", "-e", program], input=request))
        np.testing.assert_allclose(received, residual.infer(self.stage, x), atol=2e-5)
