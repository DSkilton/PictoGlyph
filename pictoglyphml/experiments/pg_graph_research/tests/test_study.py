import json
import os
import sys
import tempfile
import io
from contextlib import redirect_stdout
import unittest
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.experiments.pg_graph_research import study, queueing, audit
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
        self.lock = self.root / "experiments/eligible-embeddings.lock"
        self.lock.parent.mkdir()
        self.lock.touch()
        def fixture(root, graph, folder, build=False):
            if build:
                (folder / audit.AUDIT).write_text('{}')
                (folder / audit.INDEX).write_text('fixture')
            return None, {"graph": dict(credit="fixture", audit=sha(folder/audit.AUDIT), occurrences=sha(folder/audit.INDEX))}
        context = patch.object(audit, "inputs", side_effect=fixture)
        loader = patch.object(study.panels, "load", return_value={})
        loader.start()
        self.addCleanup(loader.stop)
        self.inputs = context.start()
        self.addCleanup(context.stop)
        self.graph = self.base / "knowledge"

    def prepare(self, resume=False, public=True):
        return study.prepare(self.root, self.output, resume=resume, graph=self.graph, public_only=public)

    def test_plan_binding_and_private_paths(self):
        for unsafe in (self.base / "contextual-cache", self.base / "canopus-source-v1", self.root / "submission-merged"):
            with self.assertRaises(ValueError):
                study.prepare(self.root, unsafe, resume=False, public_only=True, graph=self.graph)
        plan = self.prepare()
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertEqual(self.prepare(True), plan)
        with self.assertRaises(ValueError):
            self.prepare(True, False)
        with self.assertRaisesRegex(ValueError, "ticket"):
            study.read_plan(self.output, "f" * 64)
        self.inputs.side_effect = None
        self.inputs.return_value = {}, {"pinned": "changed"}
        with self.assertRaises(ValueError):
            self.prepare(True)
        with self.assertRaises(ValueError):
            study.run_phase(self.output, "P107", sha(self.output / "plan.json"), {"device": "cpu"})

    def test_resume_verifies_every_saved_file(self):
        plan = self.prepare()
        digest = sha(self.output / "plan.json")
        def calculate(phase, arm, data, device, stage):
            (stage / "predictions.csv").write_text("trial")
            return [dict(dataset="fixture", method="control", metric="top1", n=1, train_n=1, eval_sha256="set", value=.5)]
        with patch.object(study, "evaluate", side_effect=calculate) as evaluate:
            study.run_phase(self.output, "P107", digest, {"device": "cpu"})
            study.run_phase(self.output, "P107", digest, {"device": "cpu"})
            self.assertEqual(evaluate.call_count, 4)
        self.assertEqual(len(study.saved(self.output, plan)), 4)
        (self.output / "P107-full/predictions.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            study.refresh(self.output, plan)

    def test_corrupt_index_prevents_reporting(self):
        plan = self.prepare()
        (self.output/audit.INDEX).write_text("changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            study.refresh(self.output, plan)
        self.assertFalse((self.output/"index.html").exists())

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
            self.assertEqual(len(q.jobs(history=0)), 8)
            self.assertTrue(q.settings()["paused"])
            for phase, record in receipts.items():
                job = q.get(record["id"])
                self.assertIn("pictoglyphml.experiments.pg_graph_research", job["command"])
                self.assertEqual(job["target"], "0")
                self.assertEqual(job["min_free_mib"], 2048)
                self.assertFalse(job["child_locks"])
                self.assertEqual(job["command"][-3:], [phase, "--plan-sha256", sha(self.output / "plan.json")])
                self.assertEqual(Path(job["cwd"]), study.ROOT)
                self.assertEqual(job["state"], "QUEUED")
            job_id = receipts["P107"]["id"]
            q.cancel(job_id)
            queueing.enqueue(queue, self.output, plan, True)
            again = json.loads((self.output / "jobs.json").read_text())
            self.assertEqual(again["P107"]["earlier"], [job_id])
            self.assertEqual(again["P114"], receipts["P114"])
            self.assertEqual(len(q.jobs(history=0)), 8)

    def test_wrong_study_cannot_update_report(self):
        plan = self.prepare()
        with self.assertRaises(ValueError):
            study.refresh(self.output, dict(plan, phases=["P31"]))
        self.assertFalse((self.output/"index.html").exists())

    def test_summary_requires_same_panel_as_control(self):
        from pictoglyphml.experiments.pg_graph_research import report
        phase = "P107"
        dataset, metric, method, control = "linear-a-ku-ro", "exact", "prefix", "permuted"
        a = dict(phase=phase, dataset=dataset, metric=metric, method=method, n=92,
                 selected_mean=.1, full=.25, full_minus_selected=.15, eval_sha256="matched", status="COMPLETE")
        b = dict(a, method=control, full=.125)
        self.assertEqual(list(report.focus([a, b], [dict(a, control=control)]))[0]["full_gain"], .125)
        for change in (dict(n=91), dict(eval_sha256="other"), dict(status="BLOCKED_DATA")):
            self.assertFalse(list(report.focus([a, dict(b, **change)], [dict(a, control=control)])))
