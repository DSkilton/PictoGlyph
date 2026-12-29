from contextlib import closing, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
import sqlite3
import tarfile
import unittest
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_extended_research.common import sha, json_write
from pictoglyphml.experiments.pg_full_library import bullinger as b, workflow, pool, scope, stream
from pictoglyphml.experiments.pg_full_library.tests import test_bullinger
from pictoglyphml.experiments.pg_full_library.tests.test_workflow import dataset
from pictoglyphml.experiments.pg_image_library.tests import test_intake as historical
from pictoglyphml.experiments.pg_resnet_research import intake


class P132Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        f = self.fixture = historical.IntakeTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.historical_index()
        self.source, self.output = (f.library.parent / name for name in ("baseline", "new"))
        self.output.mkdir()
        self.decisions, self.extra = (f.root / name for name in ("original.csv", "supplement.csv"))
        scope.template(f.library, self.decisions)
        self.extra.write_text("path,action,evidence\nglyphs.zip,LOCAL_TRAIN_AND_SCORE,Synthetic split\n")
        sources = dict(selected=[], skipped={}, pins={"configuration": sha(f.library / "configuration.json")})
        self.enterContext(patch.object(workflow.base, "sources", return_value=sources))
        self.enterContext(patch.object(pool.cohort, "load", side_effect=lambda *_: dataset()))

    def prepare(self, extra=False, generated=False):
        f = self.fixture
        args = dict(library=f.library, local_academic=True, decisions=self.decisions)
        if generated:
            tiles = ("triage-results/review.jpg", "manifests/poster.png", "contact_sheet.png", "real.png")
            batch = [(i, f"{i:064x}", "sample", path, "", "PASS", bytes([i]) * pool.SIZE) for i, path in enumerate(tiles)]
            batch.append((4, "f"*64, "sample", "glyphs.zip", "a.png", "LOCAL_HOLD", None))
            with patch.object(stream, "batches", return_value=[batch]):
                workflow.prepare(f.root, self.source, **args)
        else:
            workflow.prepare(f.root, self.source, **args)
        self.plan = dict(root=str(f.root), scope=str(self.extra) if extra else None,
                         scope_sha256=sha(self.extra) if extra else None)
        json_write(self.output / "plan.json", self.plan)

    def build(self):
        return intake.build(self.source, self.output, self.plan)

    def test_copy_filters_generated_preserves_label_order_no_new_approvals(self):
        self.prepare(generated=True)
        previous = self.source / "pool"
        before = sha(previous / "tiles.u8")
        with patch.object(pool.cohort, "load", side_effect=AssertionError), patch.object(stream, "_decode", side_effect=AssertionError):
            result = self.build()
        self.assertEqual((result["removed"], result["added"], result["prior_holds"]), (3, 0, 1))
        self.assertEqual(result["prior_held_collections"], {"sample": 1})
        self.assertEqual(result["kept"], {"labelled": 45, "inventory": 1})
        self.assertEqual(result["plan_sha256"], sha(self.output / "plan.json"))
        self.assertEqual(result, json.loads((self.output / "pool/audit.json").read_text()))
        self.assertEqual(before, sha(previous / "tiles.u8"))
        np.testing.assert_array_equal(pool.mmap(previous)[[*range(45), -1]], pool.mmap(self.output / "pool"))
        with self.assertRaises(ValueError):
            self.build()

    def test_only_new_reviewed_archive_loaded_and_recovered(self):
        self.prepare(extra=True)
        result = self.build()
        self.assertEqual((result["added"], result["prior_holds"], result["reviewed_candidates"]), (1, 1, {"glyphs.zip": 1}))
        self.assertIn("reviewed,sample,RECOVERED,1,1", (self.output / "pool/coverage.csv").read_text())
        self.assertIn("glyphs.zip,HOLD,", self.decisions.read_text())

    def test_held_alias_blocks_reviewed_source(self):
        with closing(sqlite3.connect(self.fixture.library / "library.sqlite3")) as db, db:
            db.execute("""INSERT INTO occurrences SELECT NULL,sha,collection,'heldout/photo.png',member,bytes,1
                          FROM occurrences WHERE path='glyphs.zip'""")
        self.prepare(extra=True)
        with self.assertRaisesRegex(ValueError, "empty expansion"):
            self.build()
        self.assertFalse((self.output / "pool").exists())
        self.assertIn("EXCLUDED_ALIAS", (self.output / ".building-p132/coverage.csv").read_text())

    def test_reviewed_cannot_include_validation_pixels(self):
        self.prepare(extra=True)
        tile = dataset()[0]["validation"]["alpha"][0][0].tobytes()
        with patch.object(stream, "_decode", return_value=("PASS", tile)), self.assertRaisesRegex(ValueError, "empty expansion"):
            self.build()
        self.assertIn("LABELLED_OR_HELD_TILE", (self.output / ".building-p132/coverage.csv").read_text())

    def test_no_silent_scope_changes(self):
        self.prepare(extra=True)
        self.extra.write_text(self.extra.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.build()
        self.assertFalse((self.output / "pool").exists())

    def test_resume_checks_blocks_truncates_uncommitted_bytes(self):
        self.prepare()
        with patch.object(pool.Writer, "finish", side_effect=InterruptedError), self.assertRaises(InterruptedError):
            self.build()
        stage = self.output / ".building-p132/tiles.u8"
        with stage.open("ab") as file:
            file.write(b"trailing bytes")
        result = self.build()
        self.assertEqual(result["total"], result["source_total"])
        self.assertEqual(sha(self.source / "pool/tiles.u8"), sha(self.output / "pool/tiles.u8"))

    def test_reject_changed_committed_block_and_staging_links(self):
        self.prepare()
        with patch.object(pool.Writer, "finish", side_effect=InterruptedError), self.assertRaises(InterruptedError):
            self.build()
        stage = self.output / ".building-p132"
        (stage / "tiles.u8").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "committed"):
            self.build()
        (stage / "coverage.csv").symlink_to(self.extra)
        with self.assertRaisesRegex(ValueError, "staging"):
            self.build()
        self.assertFalse((self.output / "pool").exists())

    def test_bullinger_writer_test_letter_cannot_enter_new_training_lines(self):
        f = self.fixture
        split = test_bullinger.BullingerTests()
        split.setUp()
        self.addCleanup(split.doCleanups)
        folder = f.data / b.SOURCE
        folder.mkdir(parents=True)
        for name in b.SPLITS:
            (folder / name).write_bytes((split.folder / name).read_bytes())
        f.review.write_text(f"path,training_approved,inference_approved,review_required\n{b.LINES},false,false,publisher\n")
        config = f.library / "configuration.json"
        metadata = json.loads(config.read_text())
        metadata["source_review"] = [str(f.review), sha(f.review)]
        json_write(config, metadata)
        workflow.base.sources.return_value["pins"]["configuration"] = sha(config)
        self.decisions.unlink()
        scope.template(f.library, self.decisions)
        self.extra.write_text(f"path,action,evidence\n{b.LINES},LOCAL_TRAIN_AND_SCORE,Synthetic split\n")
        with closing(sqlite3.connect(f.library / "library.sqlite3")) as db, db, tarfile.open(f.data / b.LINES, "w:gz") as tar:
            for i, (path, member) in enumerate(split.rows, 1):
                raw = historical.png((i, 0, 0, 255))
                digest = sha256(raw).hexdigest()
                row = db.execute("INSERT INTO occurrences VALUES(NULL,?,?,?,?,?,0)", (digest, b.SOURCE, path, member, len(raw)))
                if path == b.LINES:
                    db.execute("INSERT INTO candidates VALUES(?,?)", (digest, row.lastrowid))
                    item = tarfile.TarInfo(member)
                    item.size = len(raw)
                    tar.addfile(item, BytesIO(raw))
        self.prepare(extra=True)
        self.assertEqual(json.loads((self.source / "plan.json").read_text())["bullinger"]["eligible_letters"], 2)
        result = self.build()
        self.assertEqual((result["added"], result["bullinger"]["excluded_letters"]), (2, 3))
        self.assertEqual(result["held_paths"], sorted([b.PAGES, b.WR]))
        with closing(sqlite3.connect(self.output / "pool/index.sqlite3")) as db:
            lines = db.execute("SELECT member FROM images WHERE source='reviewed' ORDER BY i").fetchall()
            self.assertEqual(lines, [("lines/1/7_8.png",), ("lines/2/7_8.png",)])

    def test_source_binding_and_count_mismatch_rejected_before_writing(self):
        self.prepare()
        self.plan["source_sha256"] = "0"*64
        json_write(self.output / "plan.json", self.plan)
        with self.assertRaisesRegex(ValueError, "matching development"):
            self.build()
        self.plan["source_sha256"] = sha(self.source / "plan.json")
        json_write(self.output / "plan.json", self.plan)
        counts = self.source / "pool/counts.json"
        values = json.loads(counts.read_text())
        values["total"] += 1
        json_write(counts, values)
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.build()
        self.assertFalse((self.output / ".building-p132").exists())
