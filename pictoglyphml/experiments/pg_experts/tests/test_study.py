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

from pictoglyphml.experiments.pg_experts import experiment, panels, report, study, training
from pictoglyphml.experiments.pg_unified import features


def sample():
    return [dict(corpus=key, group=f"{key}:section-{i}", sequences=[list("abcbac" if i % 2 else "acbca")],
                 site="test", split="train" if i < 80 else "validation")
            for key in ("rosetta-D", "rosetta-G", "indus") for i in range(84)]


def inputs():
    rows = sample()
    return rows, dict(rows_sha256=panels.fingerprint(rows), corpora={}, reserved_test_evaluated=False)


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "post-submission").mkdir()
        torch.set_num_threads(1)

    def test_schedule(self):
        self.assertEqual(len(study.JOBS), 6)
        grid = training.matrix()
        self.assertEqual(len(grid), 19)
        self.assertEqual({(c["width"], c["heads"]) for phase, c in grid.values() if phase == "P141"},
                         {(w, h) for w in (64, 128) for h in (4, 8, 16, 32)})
        self.assertEqual({c["moe"] for phase, c in grid.values() if phase == "P144"}, set(training.MODES))

    def test_nested_arm_and_independent_calibration(self):
        panels_by_arm = {}
        for arm in ("selected", "full"):
            inner, final = panels.split(sample(), arm)
            def parents(data, side):
                return {features.group_key(r) for part in data.values() for r in part[side]}
            self.assertFalse(parents(inner, "validation") & parents(inner, "train"))
            self.assertEqual(parents(inner, "train") | parents(inner, "validation"), parents(final, "train"))
            self.assertFalse(parents(final, "train") & parents(final, "validation"))
            panels_by_arm[arm] = final
        self.assertLess(parents(panels_by_arm["selected"], "train"), parents(panels_by_arm["full"], "train"))
        self.assertEqual(parents(panels_by_arm["selected"], "validation"), parents(panels_by_arm["full"], "validation"))
        rows = sample()
        rows[0]["split"] = "validation"
        with self.assertRaises(ValueError):
            panels.split(rows, "full")
        rows[0]["split"] = "test"
        with self.assertRaises(ValueError):
            panels.split(rows, "full")

    def test_verified_reuse_and_prediction(self):
        records, source = inputs()
        with patch.object(study, "records", return_value=(records, source)), redirect_stdout(StringIO()):
            output, plan, _ = study.prepare(self.root, "pilot", "cpu")
            digest = study.sha(output / "plan.json")
            job = "selected-s17"
            study.execute(output, job, digest, (records, source))
            original = study.result(output, job, deep=True)
            with patch.object(training, "fit", side_effect=AssertionError("Unexpected fit")):
                study.execute(output, job, digest, (records, source))
                rows = sample()
                for r in rows:
                    if r["corpus"] == "indus" and r["split"] == "validation":
                        r["sequences"] = [list("a?c")]
                data = experiment.run(rows, "selected", 17, 8, "cpu", output / "fits", self.root)
            self.assertEqual(original["gate"], data["gate"])
            self.assertEqual(original["final"], data["final"])
            self.assertEqual(data["rows"]["indus"][0]["unseen"], 4)
            self.assertTrue(all(r["top1"] == 0 for r in data["rows"]["indus"]))
            with self.assertRaises(ValueError):
                report.combine({job: original, "selected-s29": dict(data, seed=29)})
            for mode in ("soft", "stat-hard"):
                pred = experiment.predict(output / job, output / "fits", original, "indus", ["a"], ["c"], mode=mode)
                self.assertAlmostEqual(sum(pred["weights"].values()), 1.)
                for r in pred["candidates"]:
                    self.assertAlmostEqual(r["score"], sum(r["contributions"].values()))
            spec = original["final"]["bigru"]
            (output / "fits" / spec["path"] / "model.pt").write_bytes(b"replaced")
            with self.assertRaises(ValueError):
                study.result(output, job, deep=True)
            with self.assertRaises(ValueError):
                study.execute(output, job, digest, (records, source))

    def test_wrong_ticket_modified_plan_and_missing_worker(self):
        with patch.object(study, "records", return_value=inputs()), redirect_stdout(StringIO()):
            output, plan, _ = study.prepare(self.root, "core", "/queue")
        with self.assertRaises(ValueError):
            study.load(output, "wrong")
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            study.execute(output, "full-s17", study.sha(output / "plan.json"))
        (output / "plan.json").write_text("{}")
        with self.assertRaises(ValueError):
            study.load(output)

    def test_queue_live_ticket_duplicate_and_retry(self):
        directory = Path(os.environ.get("GPUQ", "/mnt/e/ml/projects/gpu-queue"))
        if not (directory / "gpuq/queue.py").is_file():
            self.skipTest("Requires a local GPU queue checkout for the isolated queue test")
        with patch.object(sys, "path", [str(directory), *sys.path]):
            from gpuq.queue import Queue
        queue = Queue(self.root / "isolated")
        lock = self.root / "experiments/eligible-embeddings.lock"
        lock.parent.mkdir()
        lock.touch()
        queue.configure([lock])
        queue.pause(True)
        with patch.object(study, "records", return_value=inputs()), redirect_stdout(StringIO()):
            output, _, _ = study.prepare(self.root, "core", queue.home)
            study.enqueue(queue, output)
            path = output / "jobs.json"
            tickets = json.loads(path.read_text())
            self.assertEqual(len(tickets), 6)
            path.unlink()
            study.enqueue(queue, output)
            self.assertEqual(tickets, json.loads(path.read_text()))
            job = tickets["selected-s17"]["id"]
            queue.cancel(job)
            study.enqueue(queue, output)
            changed = json.loads(path.read_text())
            self.assertEqual(changed["selected-s17"]["earlier"], [job])
            self.assertEqual(changed["full-s43"], tickets["full-s43"])
            self.assertTrue(queue.settings()["paused"])
