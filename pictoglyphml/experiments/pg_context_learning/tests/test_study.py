import json
import os
import sys
import tempfile
import io
from contextlib import redirect_stdout
import unittest
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.experiments.pg_context_learning import study, queueing
from pictoglyphml.experiments.pg_extended_research.common import sha


class StudyTests(unittest.TestCase):
    def setUp(self):
        buffer = redirect_stdout(io.StringIO())
        buffer.__enter__()
        self.addCleanup(buffer.__exit__, None, None, None)
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.base = self.root / "post-submission"
        self.base.mkdir()
        self.output = self.base / "trial"
        self.rosetta = self.base / "rosetta"
        self.lock = self.root / "experiments/eligible-embeddings.lock"
        self.lock.parent.mkdir()
        self.lock.touch()
        context = patch.object(study, "inputs", return_value=({}, {"pinned": "example"}))
        self.inputs = context.start()
        self.addCleanup(context.stop)

    def prepare(self, resume=False, public=True):
        return study.prepare(self.root, self.rosetta, self.output, resume=resume, offline=True, public_only=public)

    def test_cohorts(self):
        rows = [dict(group=f"a{i}", tokens=["α"], split="train" if i < 32 else "validation") for i in range(39)]
        data = {"greek": rows}
        full, fixed = study.cohort(data, "greek", "full")
        self.assertEqual((len(full), len(fixed)), (32, 7))
        for arm in study.ARMS[:-1]:
            chosen, held = study.cohort(data, "greek", arm)
            self.assertEqual(len(chosen), 8)
            self.assertTrue(all(r in full for r in chosen))
            self.assertEqual(held, fixed)
        self.assertNotIn("lire", study._needs(["P34"], True))
        self.assertIn("hiragana", study._needs(["P33"], False))

    def test_plan_binding_and_private_paths(self):
        for unsafe in (self.rosetta, self.base / "canopus-source-v1", self.root / "submission-merged"):
            with self.assertRaises(ValueError):
                study.prepare(self.root, self.rosetta, unsafe, resume=False, public_only=True, offline=True)
        plan = self.prepare()
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertEqual(self.prepare(True), plan)
        with self.assertRaises(ValueError):
            self.prepare(True, False)
        with self.assertRaisesRegex(ValueError, "ticket"):
            study.read_plan(self.output, "f" * 64)
        self.inputs.return_value = {}, {"pinned": "changed"}
        with self.assertRaises(ValueError):
            self.prepare(True)
        with self.assertRaises(ValueError):
            study.run_phase(self.output, "P31", sha(self.output / "plan.json"), {"device": "cpu"})

    def test_resume_verifies_every_saved_file(self):
        plan = self.prepare()
        digest = sha(self.output / "plan.json")
        def calculate(root, phase, arm, data, device, stage):
            (stage / "predictions.csv").write_text("trial")
            return [dict(dataset="fixture", method="control", metric="top1", n=1, train_n=1, eval_sha256="set", value=.5)]
        with patch.object(study, "evaluate", side_effect=calculate) as evaluate:
            study.run_phase(self.output, "P31", digest, {"device": "cpu"})
            study.run_phase(self.output, "P31", digest, {"device": "cpu"})
            self.assertEqual(evaluate.call_count, 4)
        self.assertEqual(len(study.saved(self.output, plan)), 4)
        (self.output / "P31-full/predictions.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            study.refresh(self.output, plan)

    def test_cannot_bypass_gpu_assignment(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "assigned"):
            queueing.cuda_worker()

    def test_gpuq_isolated_queue_receipts_retries_and_pause(self):
        directory = Path(os.getenv("GPUQ", "/mnt/e/ml/projects/gpu-queue"))
        if not (directory / "gpuq/queue.py").is_file():
            self.skipTest("Set GPUQ to the queue checkout for the isolated API test")
        with patch.object(sys, "path", [str(directory.resolve()), *sys.path]):
            from gpuq.queue import Queue
        home = self.root / "queue"
        q = Queue(home)
        plan = self.prepare(public=False)
        with self.assertRaisesRegex(RuntimeError, "lock"):
            queueing.enqueue(q, self.output, plan, False)
        q.configure([self.lock])
        q.pause()
        with patch.dict(os.environ, {"GPUQ_HOME": str(home)}):
            queue = queueing.connect(directory)
            queueing.enqueue(queue, self.output, plan, False)
            queueing.enqueue(queue, self.output, plan, True)
            receipts = json.loads((self.output / "jobs.json").read_text())
            self.assertEqual(set(receipts), set(study.PHASES))
            self.assertEqual(len(q.jobs(history=0)), 4)
            self.assertTrue(q.settings()["paused"])
            for phase, record in receipts.items():
                job = q.get(record["id"])
                self.assertEqual(job["target"], "0")
                self.assertFalse(job["child_locks"])
                self.assertEqual(job["command"][-3:], [phase, "--plan-sha256", sha(self.output / "plan.json")])
                self.assertEqual(Path(job["cwd"]), study.ROOT)
                self.assertEqual(job["state"], "QUEUED")
            job_id = receipts["P31"]["id"]
            q.cancel(job_id)
            queueing.enqueue(queue, self.output, plan, True)
            again = json.loads((self.output / "jobs.json").read_text())
            self.assertEqual(again["P31"]["earlier"], [job_id])
            self.assertEqual(again["P33"], receipts["P33"])
            self.assertEqual(len(q.jobs(history=0)), 4)
