import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from pictoglyphml.experiments.pg_image_library import workflow


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.output = self.root / "post-submission/image-study"
        self.output.parent.mkdir()
        self.lock = self.root / "experiments/eligible-embeddings.lock"
        self.lock.parent.mkdir()
        self.lock.touch()
        self.sources = self.enterContext(patch.object(workflow, "sources", return_value={"pins": {}, "selected": [], "skipped": {}}))

    def prepare(self, **kwargs):
        return workflow.prepare(self.root, self.output, **kwargs)

    def test_plan_binding_scope_and_queue_only(self):
        with self.assertRaises(ValueError):
            self.prepare(device="cpu", requested=["hiragana"])
        with self.assertRaises(ValueError):
            workflow.prepare(self.root, self.root / "outside")
        with self.assertRaises(ValueError):
            self.prepare(epochs=0)
        plan = self.prepare(panel="four", resnet18=True)
        self.assertEqual(plan, self.prepare(resume=True))
        with self.assertRaises(ValueError):
            self.prepare()
        with self.assertRaises(ValueError):
            self.prepare(resume=True, epochs=12)
        with self.assertRaises(ValueError):
            workflow.load_plan(self.output, "a" * 64)
        expected = workflow.sha(self.output / "plan.json")
        with self.assertRaises(ValueError):
            workflow.execute(self.output, expected, "cpu")
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "assigned"):
            workflow.execute(self.output, expected, "cuda")
        self.sources.return_value["pins"]["changed"] = "a"
        with self.assertRaises(ValueError):
            self.prepare(resume=True)

    def test_atomic_stages_hashes_and_corruption(self):
        plan = self.prepare(resnet18=True)
        digest = workflow.sha(self.output / "plan.json")
        required = workflow.requirements(plan)
        self.assertIn("resnet18.pt", required)
        for name, files in (("selected",required),("full",required),("result",workflow.REPORT)):
            self.assertFalse(workflow.completed(self.output))
            with tempfile.TemporaryDirectory(dir=self.output) as d:
                stage = Path(d)
                with self.assertRaises(ValueError):
                    workflow._publish(stage, self.output/name, files, digest, {})
                for filename in files:
                    (stage / filename).write_text("saved")
                workflow._publish(stage, self.output/name, files, digest, {})
        self.assertTrue(workflow.completed(self.output))
        (self.output / "full/gallery.jsonl").write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            self.prepare(resume=True)

    def test_single_job_both_arms_retries(self):
        directory = Path(os.getenv("GPUQ", "/mnt/e/ml/projects/gpu-queue"))
        if not (directory / "gpuq/queue.py").is_file():
            self.skipTest("Set GPUQ for the isolated queue test")
        with patch.object(sys, "path", [str(directory.resolve()), *sys.path]):
            from gpuq.queue import Queue
        queue = Queue(self.root / "test-queue")
        plan = self.prepare()
        with self.assertRaisesRegex(RuntimeError, "lock"):
            workflow.enqueue(queue, self.output, plan, False)
        queue.configure([self.lock])
        queue.pause()
        workflow.enqueue(queue, self.output, plan, False)
        workflow.enqueue(queue, self.output, plan, True)
        job, = queue.jobs(history=0)
        self.assertEqual(job["state"], "QUEUED")
        self.assertEqual(job["target"], "0")
        self.assertFalse(job["child_locks"])
        self.assertEqual(Path(job["cwd"]), workflow.ROOT)
        self.assertIn("pictoglyphml.experiments.pg_image_library", job["command"])
        self.assertEqual(job["command"][-2:], ["--plan-sha256", workflow.sha(self.output / "plan.json")])
        queue.cancel(job["id"])
        workflow.enqueue(queue, self.output, plan, True)
        self.assertEqual(json.loads((self.output / "jobs.json").read_bytes())["P123"]["earlier"], [job["id"]])
        self.assertEqual(len(queue.jobs(history=0)), 1)
