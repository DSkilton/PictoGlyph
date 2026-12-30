from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from pictoglyphml.experiments.pg_experts import panels, training
from pictoglyphml.experiments.pg_experts.tests.test_study import inputs
from pictoglyphml.experiments.pg_scaling import fitting, reporting, study
from pictoglyphml.experiments.pg_scaling.__main__ import remember


class ScaleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "post-submission").mkdir()
        self.enterContext(patch.object(study.previous, "records", side_effect=lambda *a, **k: inputs()))
        self.enterContext(redirect_stdout(StringIO()))
        torch.set_num_threads(1)

    def test_nine_settings_keep_initialisation_and_batch_order_fixed(self):
        self.assertEqual({(v["width"], v["heads"]) for v in fitting.GRID.values()},
                         {(w, h) for w in (128, 256, 512) for h in (32, 64, 128)})
        for width in (128, 256, 512):
            first = None
            for heads in (32, 64, 128):
                torch.manual_seed(29)
                model = fitting.networks.build({"a": ["i", "j"]}, dict(width=width, heads=heads))
                if first is None:
                    first = model.state_dict()
                for name, param in model.state_dict().items():
                    self.assertTrue(torch.equal(first[name], param))
                self.assertEqual(model.attention.dim, width // heads)
                scores = model("a", torch.tensor([[-2, -1, 0, 1, 1, 1, 0, -2]]))
                self.assertTrue(torch.isfinite(scores).all())
                scores.sum().backward()
                self.assertTrue(torch.isfinite(model.attention.value.weight.grad).all())
        data = panels.prepare(panels.split(inputs()[0], "full")[1])
        self.assertEqual(fitting.recipe(fitting.ANCHOR, data, 17, "cpu"),
                         training.recipe(fitting.ANCHOR, data, 17, 8, "cpu"))

    def test_paired_doublings_and_constant_effect(self):
        self.assertEqual(len(list(reporting.step_pairs(fitting.GRID))), 16)
        outcomes = {}
        for seed in (17, 29):
            outcomes[str(seed)] = dict(arm="selected", cohorts={"indus": dict(parent_counts=[2, 4])},
                                       rows={"indus": [dict(method="mha128h32", credit_by_parent=[0, 1]),
                                                        dict(method="mha128h64", credit_by_parent=[1, 3])]})
        result, = reporting.paired(outcomes)
        self.assertEqual([result[k] for k in ("parents", "seeds", "n", "gain_pp", "low_pp", "high_pp")],
                         [2, 2, 6, 50, 50, 50])

    def test_verified_resume_and_corruption(self):
        with patch.object(fitting, "GRID", {k: fitting.GRID[k] for k in ("mha128h32", "mha128h64")}):
            out, plan, _ = study.prepare(self.root, "pilot", "cpu")
            digest = study.sha(out / "plan.json")
            job = "full-s17"
            study.execute(out, job, digest)
            with patch.object(training, "fit", side_effect=AssertionError("Tried to refit")):
                study.execute(out, job, digest)
            study.execute(out, "selected-s17", digest)
            remember(out, job)
            remember(out)
            self.assertTrue((out / "memory.html").is_file())
            self.assertIn("mha128h64", (out / "doublings.csv").read_text())
            self.assertNotIn("{{DATA}}", (out / "index.html").read_text())
            fit = next((out / "fits").glob("*/model.pt"))
            fit.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                study.refresh(out, deep=True)

    def test_separate_model_volume(self):
        models = self.root / "external"
        with patch.object(fitting, "GRID", {fitting.ANCHOR: fitting.GRID[fitting.ANCHOR]}):
            out, plan, _ = study.prepare(self.root, "pilot", "cpu", model_root=models)
            study.execute(out, "selected-s17", study.sha(out / "plan.json"))
            self.assertFalse((out / "fits").exists())
            self.assertEqual(len(list(models.glob("*/*/model.pt"))), 1)
            self.assertIn(str(models), (out / "models.csv").read_text())
            with self.assertRaises(ValueError):
                study.prepare(self.root, "pilot", "cpu", model_root=self.root / "other")

    def test_live_previous_study_import_never_refits_anchor(self):
        old, pinned, rows = study.previous.prepare(self.root, "pilot", "cpu")
        with patch.object(fitting, "GRID", {k: fitting.GRID[k] for k in ("mha128h32", "mha128h64")}):
            out, plan, _ = study.prepare(self.root, "pilot", "cpu")
            job = "selected-s17"
            self.assertEqual(study.grid(plan), ["mha128h64"])
            study.execute(out, job, study.sha(out / "plan.json"))
            self.assertEqual(json.loads((out / "progress.json").read_text())["pending_anchor"], [job])
            study.previous.execute(old, job, study.sha(old / "plan.json"), (rows, pinned["source"]))
            done = study.refresh(out, deep=True)
            self.assertEqual(len(list((out / "fits").glob("*/model.pt"))), 1)
            self.assertIn(fitting.ANCHOR, done[job]["final"])
            fresh = study.result(out, job, plan)
            anchor = study.previous.result(old, job)
            anchor["cohorts"]["indus"]["questions"] = "changed"
            with self.assertRaises(ValueError):
                study.attach_anchor(fresh, anchor, old, True)

    def test_queue_isolated_repeats_and_failed_job(self):
        src = Path(os.environ.get("GPUQ", "/mnt/e/ml/projects/gpu-queue"))
        if not (src / "gpuq/queue.py").is_file():
            self.skipTest("Requires a GPU queue checkout")
        with patch.object(sys, "path", [str(src), *sys.path]):
            from gpuq.queue import Queue
        queue = Queue(self.root / "isolated")
        lock = self.root / "experiments/eligible-embeddings.lock"
        lock.parent.mkdir()
        lock.touch()
        queue.configure([lock])
        queue.pause(True)
        out, _, _ = study.prepare(self.root, "core", queue.home)
        study.enqueue(queue, out)
        jobs = out / "jobs.json"
        ids = json.loads(jobs.read_text())
        self.assertEqual(len(ids), 6)
        jobs.unlink()
        study.enqueue(queue, out)
        self.assertEqual(json.loads(jobs.read_text()), ids)
        queue.cancel(ids["selected-s17"]["id"])
        study.enqueue(queue, out)
        updated = json.loads(jobs.read_text())
        self.assertEqual(updated["selected-s17"]["earlier"], [ids["selected-s17"]["id"]])
        self.assertEqual(updated["full-s43"], ids["full-s43"])
        with self.assertRaises(ValueError):
            study.load(out, "wrong")
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            study.execute(out, "full-s17", study.sha(out / "plan.json"))
        self.assertTrue(queue.settings()["paused"])
