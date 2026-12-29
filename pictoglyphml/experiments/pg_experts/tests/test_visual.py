import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from pictoglyphml.experiments.pg_experts import visual
from pictoglyphml.experiments.pg_extended_research.common import json_write, sha
from pictoglyphml.experiments.pg_full_library import pool, transfer
from pictoglyphml.experiments.pg_image_library import workflow
from pictoglyphml.experiments.pg_resnet_research import fit, study, vision
from pictoglyphml.experiments.pg_resnet_research.tests.test_vision import fixtures


class FrozenVisualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        base = root / "post-submission"
        cls.previous = base / "p139"
        source = base / "p131"
        cls.previous.mkdir(parents=True)
        source.mkdir()
        splits, info = fixtures()
        info["reserved_test_evaluated"] = False
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            pool.store_labels(Path(tmp), splits, info)
            workflow._publish(Path(tmp), source / "pool", {"labelled.npz", "labels.json"}, "fixture", {})
        plan = dict(study=study.STUDY, jobs=fit.matrix(1), original_passes=1, root=root, source=source,
                    output=cls.previous, reserved_test_evaluated=False, receipts=dict(pool=sha(source / "pool/receipt.json")))
        json_write(cls.previous / "plan.json", plan)
        digest = sha(cls.previous / "plan.json")
        (cls.previous / "plan.sha256").write_text(digest)
        for key in ("pool", "panels"):
            with tempfile.TemporaryDirectory(dir=base) as tmp:
                json_write(Path(tmp) / "fixture.json", {})
                json_write(Path(tmp) / "indices.json", {})
                json_write(Path(tmp) / "order.json", info["records"])
                workflow._publish(Path(tmp), cls.previous / key, {"fixture.json"}, digest, {})
        for arm in ("selected", "full"):
            name = f"{arm}-library-s119"
            path = base / arm
            if arm == "selected":
                subset = {k: (x[:4], y[:4]) for k, (x, y) in splits["train"].items()}
                data = dict(splits, train=subset)
                attrs = dict(info, records=dict(info["records"], train={}))
            else:
                data, attrs = splits, info
            transfer.run("resnet18", None, data, attrs, path, "cpu", passes=0, epochs=1, seed=119)
            with tempfile.TemporaryDirectory(dir=base) as tmp:
                stage = Path(tmp)
                record = vision.run(path, data, attrs, stage, "cpu", seed=119)
                model = dict(path=path, sha256=sha(path / "model.pt"))
                json_write(stage / "metrics.json", dict(record, fit=model, job=name, reader_sha256=sha(stage / "vision.pt")))
                workflow._publish(stage, cls.previous / name, study.VISION, fit.key(study.binding(cls.previous), name), {})
        cls.plan, cls.readers, _ = visual._sources(cls.previous, 119)

    def test_gate_is_paired_and_no_answers_enter_routing(self):
        calibration, validation, pairs = visual._images(self.plan, self.readers)
        record = self.readers["full"]
        reader = visual._reader(self.previous, record)
        gate, count = visual._calibrate(reader, calibration, 119)
        self.assertEqual(count, 12)
        summary, _, usage = visual._evaluate(reader, gate, validation, record, pairs)
        hidden = validation[0], torch.full_like(validation[1], -1), validation[2].flip(0)
        other, _, changed = visual._evaluate(reader, gate, hidden, record, pairs)
        self.assertTrue(all(r["n"] == 12 and r["unseen"] == 1 for r in summary if r["dataset"] == "images"))
        self.assertTrue(all(r["top3"] == 0 for r in other))
        ordered = [row for row in summary if row["dataset"] == "ordered"]
        self.assertEqual([r["n"] for r in ordered], [5, 5, 5])
        self.assertTrue(all(row["control_top1"] == ordered[0]["top1"] for row in ordered))
        supported = np.full(len(validation[0]), next(iter(reader[0]["edges"])))
        adjusted = visual._ordered(reader, gate, validation, record, pairs, supported)
        self.assertEqual(adjusted[-1]["links_used"], len(pairs))
        unsupported = visual._ordered(reader, gate, validation, record, pairs, np.zeros_like(supported))
        self.assertEqual(unsupported[-1]["links_used"], 0)
        self.assertEqual(unsupported[-1]["top1"], unsupported[0]["top1"])
        self.assertEqual(visual._ordered(reader, gate, validation, record, pairs[:0], None), [])
        self.assertEqual(usage[:5], changed[:5])
        self.assertTrue(all(abs(sum(row[k] for k in visual.EXPERTS) - 1) < 1e-6 for row in usage))
        controls = {r["method"]: r["top1"] for r in record["rows"] if r["dataset"] == "images"}
        checks = {r["method"]: r["top1"] for r in summary}
        for key in ("shared", "retrieval", "chosen", "adaptive", "combined"):
            self.assertEqual(checks[key], controls[key])
        self.assertEqual(checks["script_hard"], controls["hard"])
        self.assertEqual(checks["script_top2"], controls["soft"])

    def test_cached_readers_predict_and_reject_corruption(self):
        output = self.previous.parent / "routing"
        visual.run(self.previous, output)
        with (output / "summary.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({r["reader"] for r in rows}, {"full-library-s119", "selected-library-s119"})
        self.assertEqual(len([r for r in rows if r["method"] == "soft"]), 2)
        path = output.parent / "crop.png"
        crop = np.full((24, 24), 255, dtype=np.uint8)
        crop[4:20, 8:15] = 0
        Image.fromarray(crop).save(path)
        with patch.object(visual.evidence, "fit_gate", side_effect=AssertionError):
            visual.run(self.previous, output)
            predicted = visual.run(self.previous, output, image=path, method="top2")
            self.assertTrue(predicted["candidates"])
            self.assertEqual(sum(w > 0 for w in predicted["weights"].values()), 2)
            json.dumps(predicted, allow_nan=False)
        (output / "gates.json").write_text("{}")
        with self.assertRaises(ValueError):
            visual.run(self.previous, output)

    def test_preceding_stays_in_the_same_parent_and_line(self):
        splits, info = fixtures()
        rows = info["records"]["validation"]["litterarum"]
        rows[2]["parent"] = "other"
        rows[4]["sequence"] = "other"
        paired = vision._ordered(splits, info, info["names"])
        self.assertEqual(paired["validation"].tolist(), [[7, 6]])

    def test_missing_seed_private_paths_and_inconsistent_panel(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            visual.run(self.previous, self.previous.parent / "other", seed=42)
        with self.assertRaises(ValueError):
            visual.run(self.previous, self.previous / "nested")
        broken = dict(self.readers, selected=dict(self.readers["selected"], order=["wrong"]))
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            visual._images(self.plan, broken)
        bad = dict(self.readers["full"], reader_sha256="0"*64)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            visual._reader(self.previous, bad)
