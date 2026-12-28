import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pictoglyphml.experiments.pg_full_library import workflow as library
from pictoglyphml.experiments.pg_extended_research.common import json_write, sha
from tools import image_catalogue as catalogue


class CatalogueTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.control = self.root / "post-submission" / "batch"
        self.control.mkdir(parents=True)
        self.record = {}

    def plan(self, phase, study, **options):
        out = self.control.parent / phase
        out.mkdir()
        self.record["out" + phase] = str(out)
        value = dict(root=str(self.root), study=study, output=str(out), device="cpu", sources=dict(selected=[]),
                     library=None, reserved_test_evaluated=False, **options)
        json_write(out / "plan.json", value)
        (out / "plan.sha256").write_text(sha(out / "plan.json"))
        return out

    def publish(self, out, name, required, data, digest=None):
        stage = out / "staging"
        stage.mkdir()
        for key in required:
            json_write(stage / key, data.get(key, {}))
        catalogue.images._publish(stage, out / name, required, digest or sha(out / "plan.json"), dict(job="42"))

    def test_pending_idempotent_and_tampered_checkpoint(self):
        out = self.plan("115", catalogue.joint.STUDY, extended=False, previous=None)
        self.assertEqual(catalogue.refresh(self.record, self.control), [])
        self.publish(out, "result", catalogue.joint.REQUIRED, {"summary.json": dict(seed=115, epochs=6, training_examples=30)})
        rows = catalogue.refresh(self.record, self.control)
        self.assertEqual(rows, catalogue.refresh(self.record, self.control))
        row, = rows
        folder = self.control / row["folder"]
        self.assertIn("P115-ranker-streams-n30-e6-p0-s115-", folder.name)
        self.assertEqual((folder / "weights.pt").resolve(), out / "result/model.pt")
        self.assertEqual(json.loads((folder / "model.json").read_bytes()), row)
        with (self.control / "models.csv").open() as stream:
            self.assertEqual(next(csv.DictReader(stream))["checkpoint_sha256"], sha(out / "result/model.pt"))
        (out / "result/model.pt").write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            catalogue.refresh(self.record, self.control)

    def test_bundled_checkpoints_and_redirected_links(self):
        lab = catalogue.images
        out = self.plan("123", lab.STUDY, sequence="rows", resnet18=True)
        info = dict(seed=119, epochs=24, ssl_epochs=8, n_train=100, metrics=dict(shared=dict(top1=.8), scratch=dict(top1=.7)))
        self.publish(out, "full", lab.requirements({"resnet18": True}),
                     {"metrics.json": info, "residual.json": dict(top1=.7), "resnet18.json": dict(top1=.9)})
        summary = dict(training={a: {"source": dict(positions=50)} for a in lab.ARMS}, settings=dict(seed=17, epochs=8),
                       rows=[dict(corpus="all", arm=a, method=m, top1=.4) for a in lab.ARMS for m in ("gru", "bigru")])
        self.publish(out, "sequence", lab.SEQUENCE, {"summary.json": summary})
        rows = catalogue.refresh(self.record, self.control)
        self.assertEqual(len(rows), 8)
        self.assertEqual(len({r["folder"] for r in rows}), 8)
        self.assertEqual(rows[1]["n_pretrain"], 100)
        self.assertEqual(rows[-1]["checkpoint_key"], "arms.full.bigru")
        link = self.control / rows[1]["folder"] / "weights.pt"
        link.unlink()
        link.symlink_to(out / "full/resnet18.pt")
        with self.assertRaisesRegex(ValueError, "Changed model catalogue"):
            catalogue.refresh(self.record, self.control)

    def test_reused_cnn_and_independent_row_model_without_reading_tiles(self):
        out = self.plan("131", library.STUDY)
        self.publish(out, "pool", {"counts.json", "coverage.csv"}, {})
        digest = library.binding(out)
        info = dict(epochs=24, seed=119, passes=1, n_train=100, n_unlabelled=250,
                    metrics=dict(shared=dict(top1=.6), scratch=dict(top1=.5)))
        prior = dict(phase="P123", sha256="a" * 64)
        self.publish(out, "cnn", library.requirements("cnn"), {"metrics.json": dict(info, reused_control=prior)}, digest)
        self.publish(out, "gru", library.requirements("gru"), {"metrics.json": info}, digest)
        cnn, baseline, gru = catalogue.refresh(self.record, self.control)
        self.assertEqual((cnn["n_pretrain"], baseline["n_pretrain"]), (250, 0))
        self.assertFalse(cnn["reused"])
        self.assertEqual(baseline["reused_control"], prior)
        self.assertEqual(gru["architecture"], "row-gru")
        (out / "pool/counts.json").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            catalogue.refresh(self.record, self.control)
