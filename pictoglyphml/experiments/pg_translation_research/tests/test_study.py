import json
import os
import sys
import tempfile
import io
from contextlib import redirect_stdout
import unittest
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.experiments.pg_translation_research import study, queueing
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
            study.run_phase(self.output, "P35", sha(self.output / "plan.json"), {"device": "cpu"})

    def test_resume_verifies_every_saved_file(self):
        plan = self.prepare()
        digest = sha(self.output / "plan.json")
        def calculate(root, phase, arm, data, device, stage):
            (stage / "predictions.csv").write_text("trial")
            return [dict(dataset="fixture", method="control", metric="top1", n=1, train_n=1, eval_sha256="set", value=.5)]
        with patch.object(study, "evaluate", side_effect=calculate) as evaluate:
            study.run_phase(self.output, "P35", digest, {"device": "cpu"})
            study.run_phase(self.output, "P35", digest, {"device": "cpu"})
            self.assertEqual(evaluate.call_count, 4)
        self.assertEqual(len(study.saved(self.output, plan)), 4)
        (self.output / "P35-full/predictions.csv").write_text("changed")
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
            self.assertEqual(len(q.jobs(history=0)), 8)
            self.assertTrue(q.settings()["paused"])
            for phase, record in receipts.items():
                job = q.get(record["id"])
                self.assertIn("pictoglyphml.experiments.pg_translation_research", job["command"])
                self.assertEqual(job["target"], "0")
                self.assertFalse(job["child_locks"])
                self.assertEqual(job["command"][-3:], [phase, "--plan-sha256", sha(self.output / "plan.json")])
                self.assertEqual(Path(job["cwd"]), study.ROOT)
                self.assertEqual(job["state"], "QUEUED")
            job_id = receipts["P35"]["id"]
            q.cancel(job_id)
            queueing.enqueue(queue, self.output, plan, True)
            again = json.loads((self.output / "jobs.json").read_text())
            self.assertEqual(again["P35"]["earlier"], [job_id])
            self.assertEqual(again["P37"], receipts["P37"])
            self.assertEqual(len(q.jobs(history=0)), 8)

    def test_gold_stream_checksums_and_no_silent_replacement(self):
        from zipfile import ZipFile
        path = self.root / "gold.zip"
        with self.assertRaises(FileNotFoundError):
            study._gold(path, True)
        with ZipFile(path, "w") as archive:
            for code in study.HASHES:
                archive.writestr(f"gold/grc-{code}/grc-{code}-goldstandards.json", b"[]")
        digest = sha(path)
        with self.assertRaisesRegex(ValueError, "revision"):
            study._gold(path, False)
        self.assertEqual(sha(path), digest)

    def test_summary_requires_same_panel_as_control(self):
        from pictoglyphml.experiments.pg_translation_research import report
        phase = "P35"
        dataset, metric, method, control = report.FOCUS[phase]
        a = dict(phase=phase, dataset=dataset, metric=metric, method=method, n=92,
                 selected_mean=.1, full=.25, eval_sha256="matched", status="COMPLETE")
        b = dict(a, method=control, full=.125)
        self.assertEqual(list(report.focus([a, b]))[0]["full_gain"], .125)
        for change in (dict(n=91), dict(eval_sha256="other"), dict(status="BLOCKED_DATA")):
            self.assertFalse(list(report.focus([a, dict(b, **change)])))

    def test_cross_phase_changes_pair_the_same_occurrences(self):
        from pictoglyphml.experiments.pg_translation_research import report
        names = {"P35-full", "P41-full"}
        for name in names:
            (self.base / name).mkdir()
        path35 = self.base / "P35-full/word-probes.jsonl"
        path41 = self.base / "P41-full/weights.jsonl"
        first, later = [], []
        for direction in ("DG", "GD"):
            for i in range(92):
                panel = "original" if i < 29 else "direct"
                x, y = (i, i + 5) if direction == "DG" else (i + 5, i)
                first.append(dict(direction=direction, panel=panel, d_index=i, g_offset=i+5, id="C",
                                  method="subword_position", top1=int(i == 0)))
                votes = {key: {"top1": int(i in (30, 31))} for key in ("constant", "adaptive", "equal")}
                later.append(dict(direction=direction, panel=panel, source=x, expected=y, passage="C", methods=votes))
        path35.write_text("".join(json.dumps(r) + "\n" for r in first))
        path41.write_text("".join(json.dumps(r) + "\n" for r in reversed(later)))
        rows = list(report.paired(self.base, names, ["full"]))
        self.assertEqual(len(rows), 18)
        all_rows = [r for r in rows if r["panel"] == "all"]
        self.assertTrue(all((r["improved"], r["declined"], r["net_correct"]) == (2, 1, 1) for r in all_rows))
        later[-1]["expected"] += 1
        path41.write_text("".join(json.dumps(r) + "\n" for r in later))
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            list(report.paired(self.base, names, ["full"]))
