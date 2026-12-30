from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from pictoglyphml.experiments.pg_expert_memory import ledger
from pictoglyphml.experiments.pg_expert_memory.__main__ import browse

PILOT = Path(__file__).resolve().parents[2] / "pg_experts" / "pilot.csv"


class LedgerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.db = self.root / "evidence.sqlite3"

    def write(self, rows):
        packet = self.root / "snapshot.csv"
        with packet.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        return packet

    def sample(self):
        with PILOT.open() as f:
            return [dict(row, width="512") for row in csv.DictReader(f) if row["arm"] == "full"
                    and row["corpus"] == "linear-b" and row["method"] in ("counts", "soft")]

    def test_identical_snapshot_once_and_distinct_studies_separate(self):
        with ledger.connect(self.db, write=True) as db:
            self.assertEqual(ledger.ingest(db, PILOT), 204)
            self.assertEqual(ledger.ingest(db, PILOT), 0)
            self.assertEqual(ledger.ingest(db, self.write(self.sample())), 2)
            self.assertEqual(db.execute("SELECT count(*) FROM studies").fetchone()[0], 2)
        with ledger.connect(self.db) as db:
            rows = list(db.execute("SELECT * FROM evidence WHERE method='soft' AND corpus='linear-b' AND arm='full'"))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(r["gain_pp"] < 0 and r["kind"] == "aggregate" and r["seed"] is None for r in rows))
            self.assertTrue(any(json.loads(r["detail"]).get("width") == "512" for r in rows))
            self.assertEqual(db.execute("SELECT count(*) FROM edges WHERE value<0 AND target='counts'").fetchone()[0],
                             db.execute("SELECT count(*) FROM evidence WHERE gain_pp<0").fetchone()[0])
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("DELETE FROM studies")

    def test_reject_inconsistent_denominators_reserved_and_ambiguous_rows(self):
        for changes in (dict(n=2), dict(parents=99), dict(arm="test"), dict(top1="nan"), dict(seeds=9),
                        dict(corpus="unknown"), dict(gain_pp=-8), dict(top3=.01), dict(method="counts"),
                        dict(reserved_test_evaluated="true")):
            with self.subTest(changes=changes):
                rows = [dict(r, reserved_test_evaluated="false") for r in self.sample()]
                rows[-1].update(changes)
                with self.assertRaises((ValueError, sqlite3.IntegrityError)), ledger.connect(self.db, write=True) as db:
                    ledger.ingest(db, self.write(rows))
        with ledger.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM studies").fetchone()[0], 0)

    def test_browser_is_offline_escaped_and_exclusive(self):
        rows = self.sample()
        rows[-1]["method"] = "</script><script>alert(1)</script>"
        output = self.root / "memory.html"
        with ledger.connect(self.db, write=True) as db:
            ledger.ingest(db, self.write(rows))
        with ledger.connect(self.db) as db:
            self.assertEqual(browse(db, output), 2)
            page = output.read_text()
            self.assertNotIn(rows[-1]["method"], page)
            self.assertNotIn("https://", page)
            self.assertNotIn(str(self.root), page)
            self.assertNotIn("{{DATA}}", page)
            with self.assertRaises(FileExistsError):
                browse(db, output)

    def test_unrelated_database_and_links_cannot_become_a_memory(self):
        self.db.touch()
        with self.assertRaises(ValueError), ledger.connect(self.db, write=True):
            pass
        self.assertEqual(self.db.read_bytes(), b"")
        alias = self.root / "alias"
        alias.symlink_to(self.db)
        with self.assertRaises(ValueError), ledger.connect(alias, write=True):
            pass

    def test_deep_receipts_partial_job_votes_and_detected_corruption(self):
        from pictoglyphml.experiments.pg_experts import study
        from pictoglyphml.experiments.pg_experts.tests.test_study import inputs

        (self.root / "post-submission").mkdir()
        with patch.object(study, "records", side_effect=lambda *_: inputs()), redirect_stdout(StringIO()):
            folder, plan, rows = study.prepare(self.root, "pilot", "cpu")
            study.execute(folder, "full-s17", study.sha(folder / "plan.json"), (rows, plan["source"]))
        with ledger.connect(self.db, write=True) as db:
            self.assertEqual(ledger.ingest(db, folder), 102)
            record = db.execute("SELECT * FROM evidence WHERE method='soft'").fetchone()
            self.assertEqual((record["seed"], record["kind"]), (17, "verified"))
            self.assertEqual(len(record["questions"]), 64)
            edges = list(db.execute("SELECT * FROM edges WHERE relation='mean_weight_on' AND subject='soft' AND corpus='indus'"))
            self.assertEqual(len(edges), 7)
            self.assertAlmostEqual(sum(r["value"] for r in edges), 1)
            browse(db, self.root / "verified.html")
        fit = next((folder / "fits").glob("*/model.pt"))
        fit.write_bytes(b"corrupted")
        with self.assertRaises(ValueError), ledger.connect(self.db, write=True) as db:
            ledger.ingest(db, folder)

    def test_scale_receipt_uses_original_seed_and_no_double_count(self):
        from pictoglyphml.experiments.pg_experts.tests.test_study import inputs
        from pictoglyphml.experiments.pg_scaling import fitting, study

        (self.root / "post-submission").mkdir()
        job = "full-s17"
        grid = {fitting.ANCHOR: fitting.GRID[fitting.ANCHOR]}
        with patch.object(fitting, "GRID", grid), patch.object(study.previous, "records", side_effect=lambda *_: inputs()), redirect_stdout(StringIO()):
            folder, plan, rows = study.prepare(self.root, "pilot", "cpu")
            stage = self.root / "stage"
            stage.mkdir()
            study.torch.set_num_threads(1)
            data = study.evaluate(rows, job, plan, folder / "fits", "cpu")
            study.json_write(stage / "metrics.json", data)
            key = study.panels.fingerprint([study.sha(folder / "plan.json"), job])
            study.workflow._publish(stage, folder / job, study.REQUIRED, key, {"device": "cpu"})
            with ledger.connect(self.db, write=True) as db:
                self.assertEqual(ledger.verified(db, folder, only_job=job), 6)
                self.assertEqual(ledger.ingest(db, folder), 0)
                row = db.execute("SELECT * FROM evidence WHERE method=?", (fitting.ANCHOR,)).fetchone()
                self.assertEqual((row["seed"], row["kind"]), (17, "verified"))
                self.assertEqual(json.loads(row["detail"])["weights_sha256"], data["final"][fitting.ANCHOR]["weights"])
                self.assertEqual(db.execute("SELECT count(*) FROM votes").fetchone()[0], 0)
