from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from pictoglyphml.experiments.pg_evidence_atlas.sqlite_export import export
from pictoglyphml.experiments.pg_translation_keys.graph import build_graph
from pictoglyphml.experiments.pg_translation_keys.snapshot import write_snapshot


class SQLiteTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "graph #1.sqlite3"

    def sample(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                CREATE TABLE node(id TEXT PRIMARY KEY, kind TEXT, properties TEXT);
                CREATE TABLE edge(source TEXT, relation TEXT, target TEXT, properties TEXT);
            """)
            for key, label in (("a", "Tablet α"), ("b", "KU-RO"), ("/hidden/c", "C:\\hidden"), ("d", "Tablet δ")):
                props = dict(label=label, image_path="/hidden/image.png", password="hidden", comment="hidden")
                db.execute("INSERT INTO node VALUES(?,?,?)", (key, "sign", json.dumps(props)))
            for source, target in (("a", "b"), ("b", "/hidden/c"), ("d", "/hidden/c"), ("d", "d")):
                db.execute("INSERT INTO edge VALUES(?,?,?,?)", (source, "points_to", target, '{"password":"hidden"}'))

    def test_preserves_exact_reference_snapshot_neighbourhood(self):
        graph = build_graph()
        write_snapshot(self.path, graph)
        original = self.path.read_bytes()
        after = export(self.path)
        self.assertEqual(original, self.path.read_bytes())
        self.assertEqual({n["id"] for n in after["nodes"]}, {n["id"] for n in graph["nodes"]})
        self.assertCountEqual([(e["source"], e["relation"], e["target"]) for e in after["edges"]],
                              [(e["source"], e["type"], e["target"]) for e in graph["edges"]])
        self.assertEqual(after["scope"], "viewer_only")
        subset = export(self.path, search="ROSETTA STONE", limit=3)
        self.assertTrue(all("pgkeys:artefact:rosetta-bm" in (e["source"], e["target"]) for e in subset["edges"]))

    def test_two_directions_depth_cap_and_private_fields(self):
        self.sample()
        near = export(self.path, search="ku-ro", limit=2)
        self.assertEqual(len(near["nodes"]), 3)
        self.assertEqual(len(near["edges"]), 2)
        self.assertTrue(all("b" in (e["source"], e["target"]) for e in near["edges"]))
        all_edges = export(self.path, search="tablet Α")
        self.assertEqual(len(all_edges["edges"]), 4)
        keys = {n["id"] for n in all_edges["nodes"]}
        self.assertTrue(all({e["source"], e["target"]} <= keys for e in all_edges["edges"]))
        data = json.dumps(all_edges)
        for private in ("/hidden", "C:", "image.png", "password", "comment", "graph #1"):
            self.assertNotIn(private, data)
        with self.assertRaisesRegex(ValueError, "No connected"):
            export(self.path, search="not here")

    def test_skip_live_snapshots_invalid_limits_and_bad_tables(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE VIEW node AS SELECT 1")
        for cap in (0, 10001, 1.5, True):
            with self.assertRaises(ValueError):
                export(self.path, limit=cap)
        with self.assertRaisesRegex(ValueError, "tables"):
            export(self.path)
        Path(str(self.path) + "-wal").touch()
        with self.assertRaisesRegex(ValueError, "WAL"):
            export(self.path)
