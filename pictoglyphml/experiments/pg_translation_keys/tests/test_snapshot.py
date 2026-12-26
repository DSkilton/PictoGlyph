import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from pictoglyphml.experiments.pg_translation_keys.snapshot import write_snapshot


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graph():
    script, language = "pgkeys:script:greek", "pgkeys:language:ancient-greek"
    return {
        "nodes": [dict(id=script, type="script", label="Greek alphabet", details={"aliases": ["Greek"]}),
                  dict(id=language, type="language", label="Ancient Greek", details={})],
        "edges": [dict(source=language, target=script, type="uses", evidence="Catalogue", status="recorded")]
    }


def make_database(path, edge_id=""):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE node(id TEXT PRIMARY KEY,kind TEXT,properties TEXT)")
        db.execute(f"CREATE TABLE edge({edge_id} source TEXT,target TEXT,relation TEXT,properties TEXT)")
        db.executemany("INSERT INTO node VALUES (?,?,?)", [
            ("script:greek", "Script", "{}"), ("ell", "language", '{"label":"Ancient Greek"}'),
            ("s", "source", '{"label":"Ancient Greek"}'), ("doc", "script", '{"value":"Greek variant"}')])
        db.execute("INSERT INTO edge VALUES (" + ("7," if edge_id else "") + "'ell','script:greek','old','{}')")


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "keys.sqlite3"
        self.source = Path(folder.name) / "base.sqlite3"

    def test_viewer(self):
        result = write_snapshot(self.path, graph())
        self.assertEqual(result["sha256"], digest(self.path))
        self.assertEqual((result["nodes"], result["edges"], result["bridges"]), (2, 1, 0))
        try:
            from pictoglyphml.experiments.pg_multimodal_lab.graph_viewer import PICTOGLYPH_SCHEMA, sqlite_graph
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional viewer dependency unavailable: {exc}")
        data = sqlite_graph(self.path, result["sha256"], PICTOGLYPH_SCHEMA, 5, search="Greek alphabet")
        self.assertEqual({item["label"] for item in data["nodes"]}, {"Greek alphabet", "Ancient Greek"})
        self.assertEqual(json.loads(data["edges"][0]["evidence"])["evidence"], "Catalogue")

    def test_extend(self):
        for i, mode in enumerate(("", "id TEXT PRIMARY KEY,", "id INTEGER PRIMARY KEY,")):
            with self.subTest(mode=mode):
                source = self.source.with_suffix(f".{i}")
                path = self.path.with_suffix(f".{i}")
                make_database(source, mode)
                expected = digest(source)
                result = write_snapshot(path, graph(), source, expected)
                self.assertEqual(digest(source), expected)
                self.assertEqual((result["nodes"], result["edges"], result["bridges"]), (6, 4, 2))
                with closing(sqlite3.connect(path)) as db:
                    self.assertEqual(db.execute("SELECT properties FROM node WHERE id='script:greek'").fetchone()[0], "{}")
                    edges = db.execute("SELECT properties FROM edge WHERE relation='candidate_match'").fetchall()
                    self.assertEqual(len(edges), 2)
                    for (raw,) in edges:
                        self.assertEqual(json.loads(raw)["status"], "unreviewed_candidate")
                        self.assertIs(json.loads(raw)["training_approved"], False)

    def test_ambiguous_either_direction(self):
        make_database(self.source)
        with closing(sqlite3.connect(self.source)) as db, db:
            db.execute("INSERT INTO node VALUES('other','script','{\"label\":\"Greek\"}')")
        data = graph()
        data["nodes"].append(dict(id="pgkeys:language:other", type="language", label="Ancient Greek"))
        self.assertEqual(write_snapshot(self.path, data, self.source, digest(self.source))["bridges"], 0)

    def test_reject_overwrite_reimport_and_corruption(self):
        write_snapshot(self.source, graph())
        expected = digest(self.source)
        with self.assertRaises(FileExistsError):
            write_snapshot(self.source, graph())
        for pin in (None, expected, "a" * 64):
            with self.assertRaises(ValueError):
                write_snapshot(self.path, graph(), self.source, pin)
            self.assertFalse(self.path.exists())
        self.assertEqual(digest(self.source), expected)
        data = graph()
        data["edges"][0]["target"] = "missing"
        with self.assertRaises(ValueError):
            write_snapshot(self.path, data)
        self.assertFalse(self.path.exists())

    def test_reject_trigger_or_wal(self):
        make_database(self.source)
        wal = Path(str(self.source) + "-wal")
        wal.touch()
        with self.assertRaisesRegex(ValueError, "WAL"):
            write_snapshot(self.path, graph(), self.source, digest(self.source))
        wal.unlink()
        with closing(sqlite3.connect(self.source)) as db, db:
            db.execute("CREATE TRIGGER t AFTER INSERT ON node BEGIN DELETE FROM edge; END")
        with self.assertRaisesRegex(ValueError, "triggers"):
            write_snapshot(self.path, graph(), self.source, digest(self.source))
        self.assertFalse(self.path.exists())
