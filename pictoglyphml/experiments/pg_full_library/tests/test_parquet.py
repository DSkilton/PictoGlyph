from collections import Counter
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from pictoglyphml.experiments.pg_full_library import parquet as reader


def image():
    sample = Image.new("L", (32, 32), 255)
    ImageDraw.Draw(sample).line((4, 26, 25, 4), width=4, fill=0)
    out = BytesIO()
    sample.save(out, format="PNG")
    return out.getvalue()


def row(**values):
    return {**dict(im=dict(bytes=image()), project="Synthetic", shelfmark="Manuscript A", gen_split="train"), **values}


def maya(**values):
    raw = image()
    return {**dict(image=dict(bytes=raw), image_sha256=sha256(raw).hexdigest(), drawing_creator="Christian Prager",
                   drawing_license="CC BY 4.0", graph_no="test-graph"), **values}


class PinTests(unittest.TestCase):
    def test_only_verified_training_shards_are_listed(self):
        self.assertEqual(Counter(key for key, _ in reader._pins()), {
            "catmus-modern": 168, "catmus-medieval": 252, "maya-twkm-huggingface": 1})


@unittest.skipUnless(find_spec("pyarrow"), "Local Parquet sources require PyArrow")
class ParquetTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.pins = {}
        self.enterContext(patch.object(reader, "_pins", return_value=self.pins))

    def shard(self, collection, rows, name="sample.parquet"):
        import pyarrow as pa
        import pyarrow.parquet as pq

        folder = self.root / collection / reader.DIRECTORIES[collection]
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / name
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
        self.pins[Path(collection).name, reader._name(path)] = path.stat().st_size, sha256(path.read_bytes()).hexdigest()
        return path

    def prior(self):
        folder = self.root / "post-submission/context-1/catmus-staged-v2"
        folder.mkdir(parents=True)
        csv = folder / "manifest-staged.csv"
        csv.write_text("group,partition\ncatmus:manuscript a,validation\ncatmus:manuscript b,train\n")
        (folder / "staging.json").write_text(json.dumps(dict(source=dict(kind="catmus"),
                                                               manifest_sha256=sha256(csv.read_bytes()).hexdigest())))
        return csv

    def stream(self, specs, start=0, permit=lambda *args: None, batch=2):
        return [r for block in reader.batches(self.root, specs, start=start, permit=permit, batch=batch) for r in block]

    def test_primary_and_alternate_splits_and_prior_parents(self):
        path = self.shard(reader.MEDIEVAL, [row(), row(shelfmark="Manuscript    B"), row(shelfmark="C"),
                                          row(gen_split="test"), row(gen_split=None), row(project="")])
        dev = path.parent.parent / "dev"
        dev.mkdir()
        (dev / path.name).write_bytes(b"never read")
        (path.parent / "not-pinned.parquet").write_bytes(b"never read")
        first = reader.preflight(self.root)
        self.assertEqual(first["rows"], 6)
        self.assertEqual({v[5] for v in self.stream(first)}, {"LOCAL_PANEL_REVIEW_REQUIRED"})
        manifest = self.prior()
        specs = reader.preflight(self.root, research_root=self.root)
        self.assertEqual([r[5] for r in self.stream(specs)], ["LOCAL_PANEL_PARENT", "LOCAL_PANEL_PARENT", "PASS",
                                                            "NON_TRAIN_SPLIT", "NON_TRAIN_SPLIT", "MISSING_PARENT_OR_PROJECT"])
        self.assertIn("OUTSIDE_TRAINING_PINS", {item["status"] for item in specs["issues"]})
        manifest.write_text("damaged")
        self.assertIn("INVALID_LOCAL_PANEL", {r["status"] for r in reader.preflight(self.root, self.root)["issues"]})

    def test_maya_row_checks_and_missing_images(self):
        self.shard(reader.MAYA, [maya(), maya(image_sha256="0"*64), maya(drawing_license=""),
                                 maya(drawing_creator="unknown"), maya(image=dict(bytes=None)), maya(graph_no="")])
        rows = self.stream(reader.preflight(self.root))
        self.assertEqual([r[5] for r in rows], ["PASS", "IMAGE_HASH_MISMATCH", "UNVERIFIED_DRAWING_RIGHTS",
                                                "UNVERIFIED_DRAWING_RIGHTS", "MISSING_EMBEDDED_BYTES", "MISSING_GRAPH_ID"])
        self.assertEqual(len(rows[0][-1]), 576)
        self.assertTrue(all(r[-1] is None for r in rows[1:]))

    def test_unknown_schema_and_decode_issues(self):
        self.shard(reader.MODERN, [dict(im=b"image only")], "a.parquet")
        self.shard(reader.MODERN, [row(im=dict(bytes=b"broken"), split="train"), row(split="dev")], "b.parquet")
        specs = reader.preflight(self.root)
        self.assertEqual([r[5] for r in self.stream(specs)], ["UNKNOWN_SCHEMA", "DECODE_ERROR", "NON_TRAIN_SPLIT"])

    def test_no_decoding_before_permission_and_resume(self):
        self.shard(reader.MODERN, [row()]*3)
        self.shard(reader.MAYA, [maya()]*4)
        specs = json.loads(json.dumps(reader.preflight(self.root)))
        rows = self.stream(specs)
        self.assertEqual([r[0] for r in rows], list(range(1, 8)))
        self.assertEqual([r[4] for r in rows], ["0", "1", "2", "0", "1", "2", "3"])
        for cursor in (0, 1, 3, 4, 7):
            self.assertEqual(rows[cursor:], self.stream(specs, start=cursor, batch=3))
        with patch.object(reader, "_decode", side_effect=AssertionError("Unexpected image decode")):
            blocked = self.stream(specs, permit=lambda *args: "PROTECTED")
        self.assertEqual(len(blocked), 7)
        self.assertEqual({r[5] for r in blocked}, {"PROTECTED"})
        self.assertTrue(all(not r[-1] for r in blocked))
        with self.assertRaises(ValueError):
            self.stream(specs, start=8)
        with self.assertRaises(ValueError):
            self.stream(specs, permit=lambda *args: "PASS")

    def test_changed_data_and_linked_paths(self):
        path = self.shard(reader.MAYA, [maya()])
        specs = reader.preflight(self.root)
        stat = path.stat()
        path.write_bytes(b"X"*stat.st_size)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(self.stream(specs)[0][5], "SHARD_HASH_MISMATCH")
        moved = path.rename(path.with_suffix(".other"))
        path.symlink_to(moved)
        with self.assertRaises(ValueError):
            self.stream(specs)
        self.assertEqual(reader.preflight(self.root)["rows"], 0)
