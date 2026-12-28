from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from pictoglyphml.experiments.pg_extended_research.common import json_write, sha
from pictoglyphml.experiments.pg_full_library import pool, transfer, workflow as library
from pictoglyphml.experiments.pg_full_library.tests.test_transfer import labelled
from pictoglyphml.experiments.pg_image_library import cohort, model, report, residual, workflow as original
from tools.image_controls import load_control
from tools import image_worker as worker


def _write_plan(path, plan):
    json_write(path / "plan.json", plan)
    (path / "plan.sha256").write_text(sha(path / "plan.json") + "\n")


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        base = root / "post-submission"
        cls.prior, cls.out = base / "old", base / "new"
        cls.prior.mkdir(parents=True)
        cls.out.mkdir()
        cls.splits, cls.info = labelled()
        records = {}
        for part, values in cls.splits.items():
            records[part] = {}
            for key, (tiles, _) in values.items():
                records[part][key] = [dict(member=f"{key}-{part}-{i}", parent=part, archive="demo", sha256=f"{part}-{key}-{i}")
                                      for i in range(len(tiles))]
        cls.info["records"] = records
        cohort.consolidate(cls.splits, cls.info)
        shared = dict(device="cpu", root=str(root), epochs=1, panel="four", library=None, archive="sample",
                      sources=dict(pins={"omniglot": "demo"}, selected=[]), reserved_test_evaluated=False)
        _write_plan(cls.prior, dict(**shared, output=str(cls.prior), study=original.STUDY, environment=original.environment(), resnet18=True, sequence=None))
        _write_plan(cls.out, dict(**shared, output=str(cls.out), study=library.STUDY, environment=library.environment(), seed=119, passes=1))
        with patch.object(cohort, "load", return_value=(cls.splits, cls.info)):
            pool.build(cls.out, library.load(cls.out))
        stage = base / "stage"
        stage.mkdir()
        model.fit(cls.splits, cls.info, "cpu", stage, epochs=1)
        for large in (False, True):
            residual.fit(cls.splits, cls.info, "cpu", stage, epochs=1, resnet18=large)
        report.provenance(cls.splits, cls.info, stage)
        for name in ("graph.json", "examples.json", "context.json", "decisions.csv"):
            (stage / name).write_text("{}")
        original._publish(stage, cls.prior / "full", original.requirements(original.load_plan(cls.prior)),
                          sha(cls.prior / "plan.json"), {"device": "cpu"})

    def test_scratch_algorithms_produce_identical_tensors(self):
        for arch in ("cnn", "residual", "resnet18"):
            with self.subTest(arch=arch):
                saved, evidence = load_control(self.prior, self.out, arch)
                self.assertEqual(evidence["checkpoint_sha256"], sha(evidence["checkpoint"]))
                self.assertEqual(evidence["n_train"], 12)
                stage = self.out / ("manual-" + arch)
                transfer.run(arch, None, self.splits, self.info, stage, "cpu", passes=0, epochs=1)
                fresh = torch.load(stage / "model.pt", map_location="cpu", weights_only=True)["shared"]
                self.assertEqual(saved.keys(), fresh.keys())
                for name, value in fresh.items():
                    self.assertTrue(torch.equal(value, saved[name]), name)

    def test_worker_skips_shared_baselines_and_preserves_library_fit(self):
        expected, binding = sha(self.out / "plan.json"), library.binding(self.out)
        images = pool.mmap(self.out / "pool")
        normal = self.out / "original-cnn"
        transfer.run("cnn", images, self.splits, self.info, normal, "cpu", epochs=1)
        reference = torch.load(normal / "model.pt", map_location="cpu", weights_only=True)
        with patch.object(model, "_fit_encoder", side_effect=AssertionError("retrained CNN baseline")), \
                patch.object(transfer, "_supervise", wraps=transfer._supervise) as fit:
            for arch in ("cnn", "residual", "resnet18"):
                for _ in range(2):
                    worker.before_fit(self.out, arch, expected, binding, self.prior, sha(self.prior / "plan.json"),
                                      worker.implementation(), "cpu")
                key = "cnn" if arch == "cnn" else arch + "-control"
                bundle = torch.load(self.out / key / "model.pt", map_location="cpu", weights_only=True)
                self.assertEqual(bundle["result"]["reused_control"]["arch"], arch)
                if arch == "cnn":
                    for component in ("shared", "scratch", "experts"):
                        for k, tensor in reference[component].items():
                            self.assertTrue(torch.equal(tensor, bundle[component][k]))
                else:
                    self.assertEqual(bundle["result"]["exposures"], 0)
            self.assertEqual(fit.call_count, 1)

    def test_wrong_callback_hash_cannot_reuse_weights(self):
        with self.assertRaisesRegex(ValueError, "implementation"):
            worker.before_fit(self.out, "cnn", sha(self.out / "plan.json"), library.binding(self.out),
                              self.prior, sha(self.prior / "plan.json"), "bad", "cpu")

    def test_incompatible_inputs_do_not_reuse(self):
        self.assertIsNone(load_control(self.prior, self.out, "gru"))
        self.assertIsNone(load_control(self.prior, self.out, "bigru"))
        self.assertIsNone(load_control(self.prior / "missing", self.out, "cnn"))
        plan = library.load(self.out)
        for changes in (dict(panel="all"), dict(seed=42), dict(epochs=2), dict(environment={}),
                        dict(sources=dict(pins={"omniglot": "another"}, selected=[]))):
            with self.subTest(changes=changes), patch.object(library, "load", return_value={**plan, **changes}):
                self.assertIsNone(load_control(self.prior, self.out, "residual"))

    def test_reject_changed_order_and_pixels(self):
        for change in ("label", "pixel"):
            splits, info = pool.load_labels(self.out / "pool")
            images, labels = splits["train"]["beta"]
            if change == "label":
                labels[1] = 0
            else:
                images[0, 0] ^= 1
            with self.subTest(change=change), patch.object(pool, "load_labels", return_value=(splits, info)):
                with self.assertRaisesRegex(ValueError, "Images or labels"):
                    load_control(self.prior, self.out, "residual")

    def test_reject_tampered_weights(self):
        path = self.prior / "full/model.pt"
        before = path.read_bytes()
        self.addCleanup(path.write_bytes, before)
        path.write_bytes(before + b"x")
        with self.assertRaisesRegex(ValueError, "files changed"):
            load_control(self.prior, self.out, "cnn")
