from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from pictoglyphml.experiments.pg_unified import __main__ as cli, workflow


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = self.root / "post-submission"
        self.previous = self.base / "P107"
        self.previous.mkdir(parents=True)
        self.output = self.base / "trial"
        self.lock = self.root / "experiments/eligible-embeddings.lock"
        self.lock.parent.mkdir()
        self.lock.touch()
        self.rows = [{"group": "a"}]
        digest = hashlib.sha256(b'[{"group":"a"}]').hexdigest()
        self.manifest = dict(rows_sha256=digest, reserved_test_evaluated=False)
        self.inputs = self.enterContext(patch.object(workflow, "inputs", return_value=(self.rows, self.manifest)))
        self.env = self.enterContext(patch.object(workflow, "environment", return_value={"code": "pinned"}))

    def prepare(self, **kwargs):
        return workflow.prepare(self.root, self.output, **kwargs)

    def execute(self, device="cpu"):
        workflow.execute(self.output, workflow.sha(self.output / "plan.json"), device)

    def call_cli(self, *args):
        with patch.object(sys, "argv", ["pg_unified", *args, "--output", str(self.output)]):
            cli.main()

    @staticmethod
    def fit(rows, manifest, device, stage):
        for name in workflow.REQUIRED | {"validation.csv"}:
            (stage / name).write_text("fixture")

    def test_pin_inputs_device_and_scope(self):
        with self.assertRaisesRegex(ValueError, "previous"):
            self.prepare()
        for unsafe in (self.root / "trial", self.base / "contextual-cache", self.previous):
            with self.assertRaises(ValueError):
                workflow.prepare(self.root, unsafe, previous=self.previous)
        plan = self.prepare(previous=self.previous, extended=True)
        self.assertEqual(plan, self.prepare(resume=True))
        with self.assertRaisesRegex(ValueError, "exists"):
            self.prepare(previous=self.previous)
        with self.assertRaisesRegex(ValueError, "scope"):
            self.prepare(extended=False, resume=True)
        with self.assertRaisesRegex(ValueError, "ticket"):
            workflow.load_plan(self.output, "a" * 64)
        with self.assertRaisesRegex(ValueError, "device"):
            self.execute()
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "assigned"):
            self.execute("cuda")

    def test_source_and_code_changes_prevent_fit(self):
        self.prepare(device="cpu")
        with patch.object(workflow, "_fit") as fit:
            self.manifest["changed"] = True
            with self.assertRaisesRegex(ValueError, "changed"):
                self.execute()
            self.rows.append({"group": "b"})
            with self.assertRaisesRegex(ValueError, "verified"):
                self.execute()
            self.env.return_value = {"code": "edited"}
            with self.assertRaisesRegex(ValueError, "environment"):
                self.execute()
            fit.assert_not_called()

    def test_partial_fit_is_not_published_and_resume_verifies_outputs(self):
        plan = self.prepare(device="cpu")
        with patch.object(workflow, "_fit", return_value=None), self.assertRaisesRegex(ValueError, "Incomplete"):
            self.execute()
        self.assertFalse(workflow.completed(self.output))
        with patch.object(workflow, "_fit", side_effect=self.fit) as fit:
            self.execute()
            self.assertTrue(workflow.completed(self.output))
            self.assertEqual(plan, self.prepare(device="cpu", resume=True))
            self.execute()
            fit.assert_called_once()
            self.assertEqual(fit.call_args.args[:3], (self.rows, self.manifest, "cpu"))
        (self.output / "result/validation.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "differs"):
            self.prepare(device="cpu", resume=True)

    def test_cpu_cli_prediction_modes_and_checkpoint_verification(self):
        with patch.object(workflow, "_fit", side_effect=self.fit):
            self.call_cli("public-check", "--research-root", str(self.root))
        self.call_cli("status")
        engine = Mock()
        engine.predict.return_value = {"ok": True}
        path = self.output / "result/model.pt"
        module = "pictoglyphml.experiments.pg_unified.engine"
        with patch.dict(sys.modules, {module: engine}):
            args = ["predict", "--corpus", "linear-a", "--left", "AB81"]
            self.call_cli(*args)
            engine.predict.assert_called_with(path, "linear-a", ["AB81"], [], {}, mode="soft")
            for mode in ("hard", "shared", "specialist"):
                self.call_cli(*args, "--mode", mode, "--right", "AB3", "AB4", "--object-type", "tablet")
                engine.predict.assert_called_with(path, "linear-a", ["AB81"], ["AB3", "AB4"], {"object_type": "tablet"}, mode=mode)
            path.write_text("changed")
            with self.assertRaisesRegex(ValueError, "differs"):
                self.call_cli(*args)
            self.assertEqual(engine.predict.call_count, 4)

    def test_single_queue_job_pause_and_retry(self):
        directory = Path(os.getenv("GPUQ", "/mnt/e/ml/projects/gpu-queue"))
        if not (directory / "gpuq/queue.py").is_file():
            self.skipTest("Set GPUQ for the isolated queue test")
        with patch.object(sys, "path", [str(directory.resolve()), *sys.path]):
            from gpuq.queue import Queue
        queue = Queue(self.root / "test-queue")
        plan = self.prepare(previous=self.previous, extended=True)
        with self.assertRaisesRegex(RuntimeError, "lock"):
            workflow.enqueue(queue, self.output, plan, False)
        queue.configure([self.lock])
        queue.pause()
        workflow.enqueue(queue, self.output, plan, False)
        workflow.enqueue(queue, self.output, plan, True)
        jobs = queue.jobs(history=0)
        self.assertEqual(len(jobs), 1)
        self.assertTrue(queue.settings()["paused"])
        job, = jobs
        self.assertEqual(job["state"], "QUEUED")
        self.assertEqual(job["target"], "0")
        self.assertFalse(job["child_locks"])
        self.assertEqual(Path(job["cwd"]), workflow.ROOT)
        self.assertIn("pictoglyphml.experiments.pg_unified", job["command"])
        self.assertEqual(job["command"][-2:], ["--plan-sha256", workflow.sha(self.output / "plan.json")])
        queue.cancel(job["id"])
        workflow.enqueue(queue, self.output, plan, True)
        receipts = json.loads((self.output / "jobs.json").read_bytes())
        self.assertEqual(receipts["P115"]["earlier"], [job["id"]])
        self.assertEqual(len(queue.jobs(history=0)), 1)
