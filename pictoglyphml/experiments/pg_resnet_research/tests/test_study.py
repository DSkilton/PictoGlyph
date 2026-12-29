from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pictoglyphml.experiments.pg_extended_research.common import json_write, sha
from pictoglyphml.experiments.pg_full_library import pool, transfer, workflow
from pictoglyphml.experiments.pg_full_library.tests.test_workflow import dataset
from pictoglyphml.experiments.pg_image_library import cohort, model, report, residual, workflow as original
from pictoglyphml.experiments.pg_image_library.tests import test_intake
from pictoglyphml.experiments.pg_resnet_research import fit, panels, study


class ScheduleTests(unittest.TestCase):
    def test_matrix(self):
        matrix = fit.matrix(1)
        self.assertEqual(len(matrix), 22)
        self.assertEqual(len({tuple(spec.items()) for spec in matrix.values()}), 22)
        for arm in ("selected", "full"):
            for recipe in ("labels", "library", "matched"):
                self.assertEqual({v["seed"] for v in matrix.values() if v["arm"] == arm and v["recipe"] == recipe}, {119, 17, 42})
        self.assertEqual(sum(s["passes"] == 4 for s in matrix.values()), 2)

    def test_selected_matched_and_excluded_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = np.broadcast_to(np.arange(17, dtype=np.uint8)[:, None], (17, 576)).copy()
            rows.tofile(root / "tiles.u8")
            audit = dict(total=17, kept=dict(labelled=10))
            json_write(root / "counts.json", audit)
            splits = dict(train={"a": (rows[[2, 5]], None), "b": (rows[[7]], None)})
            matrix = fit.matrix(1)
            def ids(recipe):
                with fit.pretraining(root, splits, matrix[f"selected-{recipe}-s17"], audit) as tiles:
                    return tiles[:, 0].tolist()
            self.assertEqual(ids("library"), [2, 5, 7, *range(10, 17)])
            self.assertEqual(set(ids("matched")), {2, 5, 7})
            self.assertEqual(len(ids("library")), len(ids("matched")))
            self.assertEqual(ids("matched"), ids("matched"))
            with self.assertRaises(ValueError), fit.pretraining(root, splits, matrix["full-library-s17"], audit):
                pass


class WorkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        fixture = test_intake.IntakeTests()
        fixture.setUp()
        cls.addClassCleanup(fixture.doCleanups)
        cls.root = fixture.root
        fixture.historical_index()
        cls.lock = fixture.experiments / "eligible-embeddings.lock"
        cls.lock.touch()
        cls.base = fixture.library.parent
        cls.previous = cls.base / "p116-p123-tiny"
        cls.previous.mkdir()
        cls.source = cls.base / "p124-p131-tiny"
        cls.output = cls.base / "p132-p139-tiny"
        sources = dict(selected=[], skipped={}, pins={})
        with patch.object(original, "sources", return_value=sources), patch.object(cohort, "load", side_effect=lambda *_: dataset()):
            workflow.prepare(cls.root, cls.source, library=fixture.library, local_academic=True, epochs=1)
        plan = dict(root=str(cls.root), study=original.STUDY, panel="all", output=str(cls.previous),
                    library=str(fixture.library), device="cuda", epochs=1, resnet18=True, sequence={"test": True},
                    sources=sources, reserved_test_evaluated=False)
        json_write(cls.previous / "plan.json", plan)
        expected = sha(cls.previous / "plan.json")
        (cls.previous / "plan.sha256").write_text(expected)
        for arm in original.ARMS:
            splits, info = cohort.subset(*dataset(), arm)
            with tempfile.TemporaryDirectory(dir=cls.base) as tmp:
                stage = Path(tmp)
                model.fit(splits, info, "cpu", stage, epochs=1)
                residual.fit(splits, info, "cpu", stage, epochs=1, resnet18=True)
                report.provenance(splits, info, stage)
                for name in original.requirements(plan):
                    if not (stage / name).exists():
                        (stage / name).write_text("{}")
                original._publish(stage, cls.previous / arm, original.requirements(plan), expected, {})
        with tempfile.TemporaryDirectory(dir=cls.base) as tmp:
            for name in original.SEQUENCE:
                (Path(tmp) / name).write_text("{}")
            original._publish(Path(tmp), cls.previous / "sequence", original.SEQUENCE, expected, {})
        for name in workflow.names("resnet18"):
            with tempfile.TemporaryDirectory(dir=cls.base) as tmp:
                stage = Path(tmp)
                transfer.run("resnet18", pool.mmap(cls.source/"pool"), *dataset(), stage, "cpu",
                             passes=int(name == "resnet18"), epochs=1)
                original._publish(stage, cls.source / name, workflow.MODEL, workflow.binding(cls.source), {})
        cls.plan = study.prepare(cls.root, cls.output, cls.previous, cls.source, None)

    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))

    def test_replayed_early_panels_and_mount_guard(self):
        for arm in original.ARMS:
            expected, info = cohort.subset(*dataset(), arm)
            splits, meta = panels.load(self.output, self.plan, arm)
            self.assertEqual(info["counts"], meta["counts"])
            for part in splits:
                for key, (x, y) in splits[part].items():
                    np.testing.assert_array_equal(x, expected[part][key][0])
                    np.testing.assert_array_equal(y, expected[part][key][1])
        self.assertEqual(self.plan, study.prepare(self.root, self.output, self.previous, self.source, None))
        with patch.object(Path, "is_mount", return_value=False), self.assertRaises(RuntimeError):
            study.locations(Path("/srv/research/PictoGlyph/research"))

    def test_cpu_fit_replays_and_detects_bad_outputs(self):
        audit = panels.read(self.output / "pool/audit.json")
        for name in ("full-labels-s119", "full-legacy-s119", "selected-labels-s119", "selected-library-s17"):
            spec = self.plan["jobs"][name]
            splits, info = panels.load(self.output, self.plan, spec["arm"])
            fitted = fit.backbone(self.output, self.plan, spec, splits, info, audit, {}, "cpu")
            self.assertEqual(fitted["reused"], spec["seed"] == 119)
            with patch.object(transfer, "run", side_effect=AssertionError):
                again = fit.backbone(self.output, self.plan, spec, splits, info, audit, {}, "cpu")
            self.assertTrue(again["reused"])
            self.assertEqual(fitted["sha256"], again["sha256"])
        with tempfile.TemporaryDirectory(dir=self.output) as tmp:
            data = fit.evaluate(self.output, self.plan, spec, audit, Path(tmp), {}, "cpu")
            self.assertEqual(data["rows"][0]["n"], 18)
            self.assertEqual(data["fit"]["sha256"], fitted["sha256"])
            self.assertFalse(data["reader_reused"])
            with tempfile.TemporaryDirectory(dir=self.output) as replay, patch.object(panels.vision, "run", side_effect=AssertionError):
                reused = fit.evaluate(self.output, self.plan, spec, audit, Path(replay), {}, "cpu")
                self.assertTrue(reused["reader_reused"])
                self.assertEqual(sha(Path(replay) / "vision.pt"), sha(Path(tmp) / "vision.pt"))
            json_write(Path(tmp) / "metrics.json", dict(data, job=name))
            dest = self.output / name
            digest = study.binding(self.output)
            original._publish(Path(tmp), dest, study.VISION, fit.key(digest, name), {})
            self.assertIn(name, study.refresh(self.output, self.plan, digest, deep=True))
            with self.assertRaises(ValueError):
                study.result(self.output, name, "wrong", deep=True)
            with self.assertRaises(ValueError):
                study.load(self.output, "incorrect-ticket")
            with (dest / "decisions.csv").open("a") as f:
                f.write("corrupt")
            with self.assertRaises(ValueError):
                study.result(self.output, name, digest, deep=True)
            dest.rename(tmp)

    def test_gpu_assignment_required(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "assigned"):
            study.execute(self.output, "P138", sha(self.output / "plan.json"), study.binding(self.output))

    def test_real_queue_retries_use_new_tickets_and_live_jobs_are_skipped(self):
        gpuq = Path(os.getenv("GPUQ", "."))
        if not (gpuq / "gpuq/queue.py").exists():
            self.skipTest("Set GPUQ for the isolated queue test")
        with patch.object(sys, "path", [str(gpuq), *sys.path]):
            from gpuq.queue import Queue
        queue = Queue(self.root / "test-queue")
        queue.configure([self.lock])
        batch = self.base / "image-queue-p116-p131"
        batch.mkdir()
        json_write(batch / "batch.json", dict(study="image-batch-v1", root=self.root, queue=queue.home,
                                               out123=self.previous, out131=self.source))
        self.assertEqual(study.locations(self.root)[0], self.output)
        first = study.enqueue(queue, self.output, self.plan)
        self.assertEqual(len(first), 22)
        self.assertEqual(first, study.enqueue(queue, self.output, self.plan))
        ticket = queue.get(first["P138"]["id"])
        self.assertIn(study.__package__, ticket["command"])
        self.assertEqual(ticket["target"], "0")
        queue.cancel(ticket["id"])
        retry = study.enqueue(queue, self.output, self.plan)
        self.assertEqual(retry["P138"]["earlier"], [ticket["id"]])
        self.assertEqual(len(queue.jobs(history=50)), 23)
        self.assertEqual(retry, study.enqueue(queue, self.output, self.plan))
