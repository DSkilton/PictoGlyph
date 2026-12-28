import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from pictoglyphml.experiments.pg_cumulative import catalogues as cat
from pictoglyphml.experiments.pg_cumulative.store import Graph
from pictoglyphml.experiments.pg_graph_research import audit, panels


class AuditTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)
        self.g = Graph(self.path / "registry.sqlite3")
        self.addCleanup(self.g.db.close)
        self.info = dict(schema=1, training_approved=False, reserved_test_evaluated=False,
                         catalogues=dict(reserved_test_evaluated=False, training_approved=False), bridges={})

    def test_component_counts_and_manifest(self):
        for key in "abcde":
            self.g.node(key, "sign", key, "sample")
        for a, b in ("ab", "cb", "ba", "dd"):
            self.g.edge(a, "friend", b, "sample")
        self.g.finish(self.info)
        result = audit.census(self.g.db, self.info)
        self.assertEqual(result["largest_components"], [3, 1, 1])
        self.assertEqual(result["isolated_by_type"], {"sign": 1})
        with self.assertRaises(ValueError):
            audit.census(self.g.db, dict(self.info, edge=0))

    def test_mismatched_graph_checksum_or_sidecar(self):
        self.g.finish(self.info)
        path = self.path/"manifest.json"
        path.write_text(json.dumps(self.info))
        (self.path/"checksums.json").write_text(json.dumps({p.name:cat.sha(p) for p in self.path.iterdir()}))
        self.assertEqual(audit.registry(self.path)[0], self.info)
        journal = self.path/"registry.sqlite3-wal"
        journal.touch()
        with self.assertRaises(ValueError):
            audit.registry(self.path)
        journal.unlink()
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            audit.registry(self.path)

    def _fixture(self):
        name = "linear-a"
        row = dict(group="linear-a:one", split="train", sequences=[["AB1", "AB2"], ["AB1"]], tokens=["AB1", "AB2", "AB1"])
        origin = cat.NAMES[name]
        attrs = dict(corpus=name, **cat._facets(name))
        uid = "object-" + cat.fingerprint([row["group"]])[:24]
        self.g.node(uid, "object", "one", origin, split="train", **attrs)
        for token, n in (("AB1", 2), ("AB2", 1)):
            sign = self.g.node(cat._uid(name, token), "sign", token, origin, representation="catalogue ID", occurrences=n, **attrs)
            self.g.edge(uid, "contains_sign", sign, origin, count=n)
        self.g.edge(uid, "contains_sign", sign, "other source", count=900)
        return row

    def test_order_counts_and_gaps(self):
        row = self._fixture()
        path = self.path / audit.INDEX
        db = sqlite3.connect(path)
        self.addCleanup(db.close)
        db.executescript(panels.SCHEMA)
        stats = panels._reconcile(self.g.db, db, "linear-a", [row], {})
        db.commit()
        self.assertEqual(stats["occurrences"], 3)
        self.assertEqual(db.execute("SELECT before,after FROM next_sign").fetchall(), [("sign:linear-a:AB1", "sign:linear-a:AB2")])
        restored = panels.load(path, cat.sha(path))["linear-a"][0]
        self.assertEqual(restored["sequences"], row["sequences"])
        self.assertIsNone(restored["site"])

    def test_graph_edits_cannot_override_source(self):
        row = self._fixture()
        for change in ("split", "site", "count"):
            db = sqlite3.connect(":memory:")
            self.addCleanup(db.close)
            db.executescript(panels.SCHEMA)
            if change == "count":
                self.g.db.execute("UPDATE evidence SET body=?", ('{"count":10}',))
            with self.assertRaises(ValueError):
                panels._reconcile(self.g.db, db, "linear-a", [dict(row, split="validation") if change=="split" else row],
                                  {row["group"]:{"site":"new"}} if change=="site" else {})

    def test_disjoint_fixed_panel_and_development_only(self):
        rows = [dict(group=str(i), split="train" if i else "validation", sequences=[[str(i)]]) for i in range(12)]
        for arm in panels.ARMS:
            train, held = panels.split({"linear-a":rows}, "linear-a", arm)
            self.assertEqual([r["group"] for r in held], ["0"])
            self.assertEqual(len(train), 11 if arm=="full" else 3)
        for change in (dict(split="test"), dict(group="1"), dict(sequences=[[]]), dict(ordered=False)):
            with self.assertRaises(ValueError):
                panels.split({"linear-a":[dict(rows[0], **change), *rows[1:]]}, "linear-a", "full")
