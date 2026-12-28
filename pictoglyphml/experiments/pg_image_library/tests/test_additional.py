import csv
from importlib.util import find_spec
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from pictoglyphml.datasets.leakage_audit import ReleaseSpec
from pictoglyphml.experiments.pg_extended_research.common import sha
from pictoglyphml.experiments.pg_image_library import additional as loader


def sample(i):
    image = Image.new("L", (96, 32), 255)
    draw = ImageDraw.Draw(image)
    draw.line((4, 29, 9 + i, 2), fill=0, width=2)
    draw.line((68, 29, 90 - i, 2), fill=0, width=3)
    content = BytesIO()
    image.save(content, format="PNG")
    return content.getvalue()


def table(path, rows):
    with path.open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class AdditionalTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def release(self, key):
        name = "modern" if key == "devanagari" else "hiragana"
        folder = self.root / "releases" / (name + "-v1-approved")
        images = self.root / "releases" / (name + "-v1-candidate")
        folder.mkdir(parents=True)
        images.mkdir()
        rows = []
        for i in range(16):
            data = sample(i)
            part = "train" if i < 12 else "validation" if i < 14 else "test"
            if part != "test":
                (images / f"{i}.png").write_bytes(data)
            rows.append(dict(id=f"{key}:{i}", partition=part, label=str(i % 2), sha256=sha256(data).hexdigest(),
                             group=f"{name}:{i//2}", training_approved="true", source_archive="demo.zip",
                             image_path=f"{i}.png", reviewed_unicode=f"class{i%2}", variant_unicode=f"U+304{i%2}",
                             source_member=f"{i}.png", material="unknown", representation="handwriting"))
        table(folder / "manifest.csv", rows)
        digest = sha(folder / "manifest.csv")
        audit = dict(manifest_sha256=digest, reviewer="DS", training_approved=True, scope="test",
                     checks=dict.fromkeys(loader.CHECKS, True), attribution=["Fictional example"])
        if name == "modern":
            audit.update(job_id="modern-cnn", status="APPROVED_LOCAL_BENCHMARK")
        else:
            audit.update(job_id="ancient-cnn", status="APPROVED_LOCAL_PUBLISHER_LABEL_BENCHMARK")
        (folder / "approval.json").write_text(json.dumps(audit))
        self.enterContext(patch.dict(loader.RELEASE, {key: ReleaseSpec(folder.name, digest)}))
        return rows, folder, images

    def latin(self, labels="1 .83 .5 .3 .97\n0 .16 .5 .3 .97", special=None):
        path = self.root / loader.LITTERARUM
        path.mkdir(parents=True)
        (path / "data.yaml").write_text("names: ['A', 'B', 'C']\nnc: 3")
        with ZipFile(path / "train-images.zip", "w") as images, ZipFile(path / "train-labels.zip", "w") as lines:
            for i in range(14):
                stem = f"CSG11_{i//2}_line-{i}_jpg.rf.a001"
                images.writestr("images/" + stem + ".png", sample(i))
                lines.writestr("labels/" + stem + ".txt", special.get(i, labels) if special else labels)
        self.enterContext(patch.object(loader, "PIN", {file.name: sha(file) for file in path.iterdir()}))
        self.enterContext(patch.object(loader, "LATIN_CLASSES", 3))
        return path

    def test_benchmark_parent_separation_and_reserved_unopened(self):
        self.release("devanagari")
        splits, info = loader.load(self.root, self.root, ["devanagari"])
        groups = {}
        for part in loader.SPLITS:
            x, y = splits[part]["devanagari"]
            self.assertEqual(x.shape, (len(y), 576))
            self.assertEqual(x.dtype, np.uint8)
            self.assertEqual(len(x), len(info["records"][part]["devanagari"]))
            for record in info["records"][part]["devanagari"]:
                self.assertEqual(groups.setdefault(record["parent"], part), part)
        self.assertEqual(groups["modern:6"], "validation")
        self.assertNotIn("modern:7", groups)
        self.assertEqual(info["sources"]["devanagari"]["details"]["reserved_unopened"], 2)
        self.assertEqual(info["tokens"]["devanagari"], ["class0", "class1"])

    def test_changed_scope_manifest_and_pixels(self):
        _, folder, images = self.release("devanagari")
        (images / "0.png").write_bytes(sample(3))
        with self.assertRaisesRegex(ValueError, "photo changed"):
            loader.load(self.root, self.root, ["devanagari"])
        path = folder / "approval.json"
        audit = json.loads(path.read_bytes())
        audit["checks"]["rights"] = False
        path.write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError, "approval"):
            loader.preflight(self.root, self.root, ["devanagari"])
        (folder / "manifest.csv").write_text("")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            loader.preflight(self.root, self.root, ["devanagari"])

    def test_reviewed_context_is_bound_to_development_only(self):
        rows, _, _ = self.release("hiragana")
        context = self.root / "annotations/hiragana-context/context-approved.csv"
        context.parent.mkdir(parents=True)
        table(context, [dict(id=r["id"], sha256=r["sha256"], period="known", date_start="1510",
                             date_end="1517", material="paper", representation="ink", region="test region",
                             reviewer="reviewer", evidence="manuscript") for r in rows if r["partition"] != "test"])
        with patch.object(loader.hiragana, "CONTEXT_SHA", sha(context)):
            _, info = loader.load(self.root, self.root, ["hiragana"])
            row = info["records"]["validation"]["classical-hiragana"][0]
            self.assertEqual((row["date_min"], row["date_max"], row["material"]), (1510, 1517, "paper"))
            context.write_text("")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                loader.preflight(self.root, self.root, ["hiragana"])

    @unittest.skipUnless(find_spec("yaml"), "Optional Corpus Litterarum reader requires PyYAML")
    def test_latin_train_only_order_and_parent_integrity(self):
        path = self.latin()
        (path / "test-images.zip").write_bytes(b"never open")
        splits, info = loader.load(self.root, self.root, ["litterarum"])
        groups = {}
        for part in loader.SPLITS:
            records = info["records"][part]["litterarum"]
            self.assertEqual(splits[part]["litterarum"][1].tolist(), [0, 1] * (len(records)//2))
            for i, record in enumerate(records):
                self.assertEqual(groups.setdefault(record["parent"], part), part)
                self.assertEqual(record["position"], i % 2)
                self.assertEqual(record["sequence"], records[i - i % 2]["sequence"])
                self.assertTrue(record["parent"].startswith("litterarum:page:"))
        self.assertEqual(len(groups), 7)
        (path / "train-labels.zip").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            loader.preflight(self.root, self.root, ["litterarum"])

    @unittest.skipUnless(find_spec("yaml"), "Optional Corpus Litterarum reader requires PyYAML")
    def test_latin_unseen_and_position_gaps_for_blank_boxes(self):
        partition = loader._partition([f"litterarum:page:csg11_{i}" for i in range(7)], latin=True)
        val = next(i for i in range(7) if partition[f"litterarum:page:csg11_{i}"] == "validation")
        self.latin(special={val*2: "0 .16 .5 .3 .97\n1 .5 .5 .1 .97\n2 .83 .5 .3 .97"})
        splits, info = loader.load(self.root, self.root, ["litterarum"])
        self.assertEqual(len(info["tokens"]["litterarum"]), 2)
        self.assertEqual(splits["validation"]["litterarum"][1].tolist(), [0, -1, 0, 1])
        self.assertEqual([r["position"] for r in info["records"]["validation"]["litterarum"]], [0, 2, 0, 1])

    @unittest.skipUnless(find_spec("yaml"), "Optional Corpus Litterarum reader requires PyYAML")
    def test_preflight_checks_label_schema_before_loading_pixels(self):
        self.latin(special={0: "0 .75 .15"})
        with patch.object(loader, "_grey", side_effect=AssertionError("Preflight should skip pixels")):
            with self.assertRaisesRegex(ValueError, "YOLO"):
                loader.preflight(self.root, self.root, ["litterarum"])

    @unittest.skipUnless(find_spec("yaml"), "Optional Corpus Litterarum reader requires PyYAML")
    def test_duplicate_line_data_cannot_cross_splits(self):
        with patch(__name__ + ".sample", return_value=sample(1)):
            self.latin()
        with self.assertRaisesRegex(ValueError, "cross partitions"):
            loader.load(self.root, self.root, ["litterarum"])

    def test_geometry_and_unsupported_sources(self):
        for payload in [b"0 .2 .4 nan .3", b"0 .2 .4 0 .3", b"2 .2 .4 .2 .3", b"0 .2 .4 .2"]:
            with self.assertRaises(ValueError):
                loader._boxes(payload, (100, 100), ["A", "B"])
        self.assertEqual(loader._boxes(b"0 0 0 1 0 1 1", (15, 7), ["A"])[0][3], [0, 0, 15, 7])
        for sources in [["litterarum", "litterarum"], ["arbitrary"]]:
            with self.assertRaises(ValueError):
                loader.preflight(self.root, self.root, sources)
        self.assertEqual(loader._origin("CSG11-page_7_99.jpg.rf.abcd"), "page:csg11-page_7")
        self.assertEqual(loader._origin("Latin_jpg.rf.001"), "line:latin")
