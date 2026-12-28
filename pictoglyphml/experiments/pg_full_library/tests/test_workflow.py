from contextlib import closing, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_full_library import pool, scores, scope, workflow
from pictoglyphml.experiments.pg_image_library.tests import test_intake, test_model


def dataset():
    splits, info = test_model.dataset()
    info["records"] = {part: {k: [dict(parent=f"{part}/{k}{i}", archive="train.zip", member=f"{k}{i}",
                                         sha256=sha256(x).hexdigest()) for i, x in enumerate(tiles)]
                              for k, (tiles, _) in split.items()} for part, split in splits.items()}
    return pool.cohort.consolidate(splits, info)


class WorkTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        fixture = test_intake.IntakeTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.historical_index()
        self.fixture = fixture
        self.output = fixture.library.parent / "study"
        self.lock = fixture.experiments / "eligible-embeddings.lock"
        self.lock.touch()
        self.enterContext(patch.object(workflow.base, "sources", return_value=dict(selected=[], skipped={}, pins={})))
        self.enterContext(patch.object(pool.cohort, "load", side_effect=lambda *_: dataset()))

    def prepare(self, **opts):
        return workflow.prepare(self.fixture.root, self.output, library=self.fixture.library, local_academic=True, epochs=1, **opts)

    def test_permission_and_pairing(self):
        with self.assertRaisesRegex(ValueError, "local-academic"):
            workflow.prepare(self.fixture.root, self.output, library=self.fixture.library)
        plan = self.prepare()
        counts = json.loads((self.output / "pool/counts.json").read_bytes())
        self.assertEqual(counts["scanned"]["inventory"], 5)
        self.assertEqual(counts["kept"]["labelled"], 45)
        self.assertIn("SOURCE_PENDING", (self.output / "pool/coverage.csv").read_text())
        self.assertEqual(plan, self.prepare(resume=True))
        with self.assertRaises(ValueError):
            self.prepare(resume=True, passes=2)
        with self.assertRaises(ValueError):
            self.prepare()
        with self.assertRaises(ValueError):
            workflow.load(self.output, "0"*64)
        with self.assertRaisesRegex(RuntimeError, "assigned"), patch.dict(os.environ, {}, clear=True):
            workflow.execute(self.output, "cnn", workflow.sha(self.output / "plan.json"), workflow.binding(self.output))
        with self.assertRaises(ValueError):
            workflow.execute(self.output, "cnn", workflow.sha(self.output / "plan.json"), workflow.binding(self.output), "cpu")
        with (self.output / "pool/tiles.u8").open("r+b") as file:
            file.write(b"bad")
        with self.assertRaises(ValueError):
            self.prepare(resume=True)

    def test_scoped_new_review_and_held_path_priority(self):
        src = self.fixture.library
        csv = self.fixture.root / "scope.csv"
        scope.template(src, csv)
        pending = scope.review(src, csv)
        self.assertEqual(pending["decisions"]["glyphs.zip"]["action"], "HOLD")
        csv.write_text("path,action,evidence\nglyphs.zip,LOCAL_TRAIN_AND_SCORE,\n")
        with self.assertRaises(ValueError):
            scope.review(src, csv)
        csv.write_text("path,action,evidence\nglyphs.zip,LOCAL_TRAIN_AND_SCORE,Synthetic sample\n")
        plan = self.prepare(decisions=csv)
        gate = scope.Gate(plan["scope"], lambda *_: None)
        self.assertIsNone(gate("sample", "glyphs.zip", "ok.png", ""))
        self.assertTrue(gate("sample", "glyphs.zip", "eval/abc.png", ""))
        self.assertTrue(gate("sample", "glyphs.zip", "test/abc.png", ""))
        self.assertTrue(gate("sample", "a/mdiw13/a.zip", "a.png", ""))
        self.assertTrue(gate("sample", "scripts/egyptian-mmm/a.zip", "a.png", ""))
        self.assertTrue(gate("sample", "x/classical-hiragana/a.zip", "a.png", ""))
        self.assertNotIn("SOURCE_PENDING", (self.output / "pool/coverage.csv").read_text())
        self.assertIn("false,false", self.fixture.review.read_text())

    def test_held_alias_protects_the_chosen_copy(self):
        decisions = self.fixture.root / "holds.csv"
        decisions.write_text("path,action,evidence\nalias.png,HOLD,\n")
        self.prepare(decisions=decisions)
        self.assertIn("EXCLUDED_ALIAS,0,1", (self.output / "pool/coverage.csv").read_text())

    def test_prediction_restart_and_integrity(self):
        m = self.output / "gru"
        m.mkdir(parents=True)
        (m / "receipt.json").write_text("{}")
        (m / "metrics.json").write_text(json.dumps(dict(methods=["shared"], tokens={"a":["x","y"]}, order=["a"])))
        tiles = np.zeros((8, 576), dtype=np.uint8)
        chunk = {"shared": (np.zeros(4,dtype=np.int32), np.ones(4,dtype=np.float32))}
        def fail(*args):
            yield chunk
            raise RuntimeError("interrupted")
        with patch.object(scores.transfer, "WINDOW", 4), patch.object(scores.transfer, "score_pool", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                scores.save(self.output, m, tiles, "cpu", "identity", {})
        with patch.object(scores.transfer, "score_pool", return_value=[chunk]) as resumed:
            scores.save(self.output, m, tiles, "cpu", "identity", {})
            self.assertEqual(len(resumed.call_args.args[1]), 4)
        data = np.load(self.output / "gru-scores/scores.npy", allow_pickle=False)
        self.assertEqual(len(data), 8)

    def test_training_pixels_cannot_include_held_duplicates(self):
        from pictoglyphml.experiments.pg_full_library import stream
        splits, _ = dataset()
        tile = splits["validation"]["alpha"][0][0].tobytes()
        batch = [(i, sha256(str(i).encode()).hexdigest(), "sample", "a", "file", "PASS", tile) for i in range(5)]
        with patch.object(stream, "batches", return_value=[batch]):
            self.prepare()
        self.assertIn("LABELLED_OR_HELD_TILE,0,5", (self.output / "pool/coverage.csv").read_text())
        self.assertEqual(len(pool.mmap(self.output / "pool")), 45)

    def test_interrupt_resume_cursor_and_provenance(self):
        from pictoglyphml.experiments.pg_full_library import stream
        original = stream.batches
        def fail(*args, **kwargs):
            kwargs["batch"] = 3
            yield next(original(*args, **kwargs))
            raise RuntimeError("power cut")
        with patch.object(stream, "batches", side_effect=fail), self.assertRaisesRegex(RuntimeError, "power cut"):
            self.prepare()
        with (self.output / ".building/tiles.u8").open("ab") as file:
            file.write(b"uncommitted")
        self.prepare(resume=True)
        self.assertEqual((self.output / "pool/tiles.u8").stat().st_size % 576, 0)
        with closing(sqlite3.connect(self.output / "pool/index.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT sum(scanned) FROM chunks WHERE source='inventory'").fetchone()[0], 5)
            self.assertEqual(db.execute("SELECT max(i)+1 FROM images").fetchone()[0], len(pool.mmap(self.output / "pool")))

    def test_public_cpu_control_and_scoring(self):
        plan = workflow.prepare(self.fixture.root, self.output, device="cpu", epochs=1)
        digest = workflow.binding(self.output)
        expected = workflow.sha(self.output / "plan.json")
        for arch in ("cnn", "gru"):
            workflow.execute(self.output, arch, expected, digest, "cpu")
        self.assertEqual(workflow.refresh(self.output, plan), ["cnn", "gru"])
        scores.inspect(self.output, 0, ["cnn", "gru", "gru-control"])
        with self.assertRaises(ValueError):
            scores.inspect(self.output, -1, ["cnn"])
        preds = self.output / "cnn-scores/scores.npy"
        p = np.load(preds, allow_pickle=False)
        self.assertEqual(len(p), 45)
        self.assertIn("adaptive", p.dtype.names)
        self.assertNotIn("known", p.dtype.names)
        self.assertIn("gru,scratch", (self.output / "summary.csv").read_text())
        self.assertTrue((self.output / "index.html").stat().st_size > 1000)
        preds.write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            workflow.refresh(self.output, plan)

    def test_isolated_queue_retry_from_one_failed_job(self):
        directory = Path(os.getenv("GPUQ", "/mnt/e/ml/projects/gpu-queue"))
        if not (directory / "gpuq/queue.py").is_file():
            self.skipTest("Set GPUQ for isolated queue test")
        with patch.object(sys, "path", [str(directory.resolve()), *sys.path]):
            from gpuq.queue import Queue
        queue = Queue(self.fixture.root / "isolated")
        plan = self.prepare()
        with self.assertRaisesRegex(RuntimeError, "lock"):
            workflow.enqueue(queue, self.output, plan, False)
        queue.configure([self.lock])
        queue.pause()
        workflow.enqueue(queue, self.output, plan, False)
        workflow.enqueue(queue, self.output, plan, True)
        jobs = queue.jobs(history=0)
        self.assertEqual(len(jobs), 5)
        self.assertEqual({j["command"][-5] for j in jobs}, set(workflow.JOBS))
        for job in jobs:
            self.assertEqual(job["target"], "0")
            self.assertEqual(job["command"][-1], workflow.binding(self.output))
            self.assertEqual(Path(job["cwd"]), workflow.ROOT)
            self.assertEqual(job["state"], "QUEUED")
        queue.cancel(jobs[2]["id"])
        workflow.enqueue(queue, self.output, plan, True)
        self.assertEqual(len(queue.jobs(history=0)), 5)
        self.assertEqual(sum(r["attempt"] for r in json.loads((self.output / "jobs.json").read_bytes()).values()), 6)
