import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pictoglyphml.experiments.pg_full_library.tests.test_workflow import dataset
from tools import resnet_resume as resume


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.out = self.root / "study"
        (self.out / "pool").mkdir(parents=True)
        (self.out / "panels").mkdir()
        (self.out / "panels/indices.json").write_text("{}")
        (self.out / "plan.json").write_text("{}")
        self.plan = dict(source=str(self.root), jobs=resume.fit.matrix(1), receipts=dict(pool="receipt"))

    def test_caps_only_resnet_and_restores_original_after_error(self):
        normal = resume.transfer._batch
        with self.assertRaisesRegex(RuntimeError, "stop"), resume.evaluation_batches(16):
            self.assertEqual(resume.transfer._batch("resnet18", "cuda"), 16)
            self.assertEqual(resume.transfer._batch("cnn", "cuda"), normal("cnn", "cuda"))
            raise RuntimeError("stop")
        self.assertIs(resume.transfer._batch, normal)

    def test_replay_preserves_weights_and_scores_and_rejects_corruption(self):
        torch.set_num_threads(1)
        splits, info = dataset()
        images = np.concatenate([x for x, _ in splits["train"].values()])
        n = len(images)
        resume.json_write(self.out / "pool/audit.json", dict(total=n, kept=dict(labelled=n)))
        inputs = ("data", "labels", resume.sha(self.out / "panels/indices.json"))
        key = resume.fit.key("resnet18", self.plan["jobs"][resume.NAME], inputs, "version", 24, n, "cpu", None, None)
        folder = self.root / "resnet-fits-p133" / f".resume-{key}"
        self.enterContext(patch.object(resume.panels, "pinned", return_value={"labelled.npz": "data", "labels.json": "labels"}))
        self.enterContext(patch.object(resume.fit, "_version", return_value="version"))
        self.enterContext(patch.object(resume.panels, "load", return_value=(splits, info)))

        def save_last(net, training, history, progress, state):
            cursor = dict(phase="supervised", epoch=24, exposures=n, history=history)
            progress.save(cursor, net, torch.optim.AdamW(net.parameters()))
            return net.eval()

        with patch.object(resume.transfer, "_supervise", side_effect=save_last):
            control = resume.transfer.run("resnet18", images, splits, info, self.root / "reference", "cpu",
                                          epochs=24, seed=17, resume_dir=folder)
        path, digest = resume.checkpoint(self.out, self.plan, "cpu")
        evidence = dict(checkpoint_sha256=digest, validation_batch=16, epoch=24)
        stage = self.out / "stage"
        stage.mkdir()
        for name in ("_pretrain", "_supervise", "run"):
            self.enterContext(patch.object(resume.transfer, name, side_effect=AssertionError("retraining")))
        result = resume.evaluate(self.out, self.plan, path, evidence, stage, dict(device="cpu"), "cpu")
        self.assertEqual(resume.sha(path), digest)
        self.assertEqual(result["n_validation"], control["n"])
        self.assertEqual(result["rows"][0]["top1"], control["top1"])
        self.assertEqual(set(p.name for p in stage.iterdir()), resume.study.VISION - {"metrics.json"})
        original = torch.load(path, weights_only=True)["net"]
        saved = torch.load(Path(result["fit"]["path"]) / "model.pt", weights_only=True)
        self.assertEqual(original.keys(), saved["shared"].keys())
        self.assertTrue(all(torch.equal(v, saved["shared"][k]) for k, v in original.items()))
        with self.assertRaisesRegex(ValueError, "configuration"):
            resume.restore(path, digest, splits, info, n + 1, "cpu")
        index = json.loads((folder / "progress.json").read_bytes())
        index["cursor"]["epoch"] = 23
        resume.json_write(folder / "progress.json", index)
        with self.assertRaisesRegex(ValueError, "epoch 24"):
            resume.checkpoint(self.out, self.plan, "cpu")
        index["cursor"]["epoch"] = 24
        resume.json_write(folder / "progress.json", index)
        with path.open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaises(ValueError):
            resume.checkpoint(self.out, self.plan, "cpu")

    @unittest.skipUnless(os.getenv("GPUQ"), "Requires a local gpu-queue checkout")
    def test_only_missing_ticket_queued_once_in_isolated_database(self):
        with patch.object(sys, "path", [os.environ["GPUQ"], *sys.path]):
            from gpuq.queue import Queue
        queue = Queue(self.root / "queue")
        binding = "a" * 64
        first = f"pg139-{binding[:32]}-{resume.NAME}-1"
        job = queue.submit("pictoglyph", ["true"], key=first)
        with queue.transaction() as db:
            db.execute("UPDATE jobs SET state='FAILED' WHERE id=?", (job,))
        old = dict(id=job, key=first, attempt=1, earlier=[])
        resume.json_write(self.out / "jobs.json", {resume.NAME: old})
        done = dict.fromkeys(self.plan["jobs"])
        del done[resume.NAME]
        self.enterContext(patch.object(resume, "check_plan", return_value=self.plan))
        self.enterContext(patch.object(resume.study, "binding", return_value=binding))
        self.enterContext(patch.object(resume.study, "refresh", return_value=done))
        self.enterContext(patch.object(resume, "checkpoint", return_value=(self.out / "fake", "b" * 64)))
        extra = done.pop("P138")
        with self.assertRaisesRegex(ValueError, "Other"):
            resume.submit(queue, self.out, job)
        done["P138"] = extra
        ticket = resume.submit(queue, self.out, job)
        self.assertEqual(ticket, resume.submit(queue, self.out, job))
        self.assertEqual(ticket["earlier"], [job])
        self.assertEqual(queue.get(job)["state"], "FAILED")
        self.assertEqual(len(queue.jobs(0)), 1)
        self.assertEqual(queue.get(ticket["id"])["guard"]["validation_batch"], 16)
        with queue.transaction() as db:
            db.execute("UPDATE jobs SET state='SUCCEEDED' WHERE id=?", (ticket["id"],))
        done[resume.NAME] = {}
        self.assertIsNone(resume.submit(queue, self.out, job))
        self.assertFalse(queue.jobs(0))
