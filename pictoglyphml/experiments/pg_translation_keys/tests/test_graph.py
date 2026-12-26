import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from pictoglyphml.experiments.pg_translation_keys.__main__ import export
from pictoglyphml.experiments.pg_translation_keys.graph import build_graph, load_catalogue


class CatalogueTests(unittest.TestCase):
    def setUp(self):
        self.graph = build_graph()
        self.nodes = {node["id"].removeprefix("pgkeys:"): node for node in self.graph["nodes"]}

    def targets(self, key, relation):
        return {e["target"].removeprefix("pgkeys:") for e in self.graph["edges"]
                if e["source"] == "pgkeys:" + key and e["type"] == relation}

    def test_rosetta_languages_and_scripts(self):
        key = "artefact:rosetta-bm"
        self.assertEqual(self.nodes[key]["details"]["translation_key_type"], "BILINGUAL_TEXT")
        self.assertEqual(self.targets(key, "attests_language"), {"language:egyptian", "language:ancient-greek"})
        expected = [("egyptian-hieroglyphic", "egyptian"), ("demotic", "egyptian"), ("greek", "ancient-greek")]
        texts = sorted(self.targets(key, "has_version"))
        self.assertEqual(len(texts), 3)
        for text, (script, language) in zip(texts, expected):
            self.assertEqual(self.targets(text, "written_in"), {"script:" + script})
            self.assertEqual(self.targets(text, "in_language"), {"language:" + language})
        self.assertIn("language:egyptian", self.targets("language:coptic", "later_stage_of"))
        self.assertEqual(self.targets("artefact:cippi-malta", "attests_language"),
                         {"language:ancient-greek", "language:phoenician"})

    def test_translation_boundaries(self):
        self.assertEqual(len(self.targets("artefact:k-3118", "uses_script")), 1)
        self.assertEqual(len(self.targets("artefact:k-3118", "attests_language")), 2)
        self.assertEqual(self.nodes["version:letoon:3"]["details"]["role"], "summary")
        self.assertEqual(self.nodes["artefact:behistun"]["details"]["translation_key_type"], "MULTILINGUAL_TEXT")
        self.assertEqual(self.targets("language:babylonian", "dialect_of"), {"language:akkadian"})
        for item in ("artefact:pyrgi", "artefact:xian"):
            self.assertIsNone(self.nodes[item]["details"]["translation_key_type"])
            self.assertFalse(self.targets(item, "has_version"))
            self.assertTrue(self.targets(item, "has_text"))
        self.assertFalse(any("translates" in e["type"] for e in self.graph["edges"]))

    def test_all_evidence_endpoints_and_focus(self):
        focus = {k for k, n in self.nodes.items() if n["details"].get("focus")}
        self.assertEqual(focus, {"script:" + code for code in
                                 ("egyptian-hieroglyphic", "cuneiform", "han", "linear-b", "coptic", "phoenician", "maya", "indus")})
        self.assertFalse(self.targets("script:indus", "writes"))
        urls = {n["details"]["url"] for n in self.nodes.values() if n["type"] == "source"}
        touched = set()
        for edge in self.graph["edges"]:
            touched.update([edge["source"], edge["target"]])
            self.assertFalse(edge["training_approved"])
            self.assertTrue(set(edge["evidence"].split(" | ")) <= urls)
        self.assertEqual(touched, {n["id"] for n in self.nodes.values()})
        for key, node in self.nodes.items():
            self.assertFalse(node["details"]["training_approved"])
            if node["type"] == "version":
                self.assertEqual(len(self.targets(key, "written_in")), 1)
                self.assertEqual(len(self.targets(key, "in_language")), 1)

    def test_invalid_claims_rejected(self):
        for change in ({"script": "indus"}, {"role": "co_attested"}, {"language": "no_such_language"}):
            data = load_catalogue()
            data["artefacts"][0]["versions"][0].update(change)
            with self.assertRaises(ValueError):
                build_graph(data)
        data = load_catalogue()
        data["artefacts"][0]["sources"] = []
        with self.assertRaises(ValueError):
            build_graph(data)

    def test_extension_only_bundles_public_reference_data(self):
        with tempfile.TemporaryDirectory() as folder:
            out, base = Path(folder) / "out", Path(folder) / "base.sqlite3"
            with closing(sqlite3.connect(base)) as db, db:
                db.executescript("""
                    CREATE TABLE node(id TEXT PRIMARY KEY,kind TEXT,properties TEXT);
                    CREATE TABLE edge(id INTEGER PRIMARY KEY,source TEXT,relation TEXT,target TEXT,properties TEXT);
                    INSERT INTO node VALUES('artefact:rosetta-bm','artefact','{"private":"private-marker"}');
                    INSERT INTO node VALUES('script:greek','script','{}');
                    INSERT INTO node VALUES('language:phoenician','language','{}');
                """)
            pin = hashlib.sha256(base.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                export(out, base, "0"*64)
            self.assertFalse(out.exists())
            summary = export(out, base, pin)
            self.assertEqual(summary["snapshot"]["bridges"], 3)
            self.assertEqual(summary["artefacts"], {"translation_key": 8, "comparison": 2})
            self.assertEqual(hashlib.sha256(base.read_bytes()).hexdigest(), pin)
            with closing(sqlite3.connect(out / "knowledge-graph.sqlite3")) as db:
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone(), ("ok",))
                self.assertEqual(db.execute("SELECT count(*) FROM edge WHERE relation='candidate_match'").fetchone(), (3,))
                self.assertEqual(db.execute("SELECT count(*) FROM node WHERE properties LIKE '%private-marker%'").fetchone(), (1,))
            for name in ("graph.json","index.html","summary.json"):
                self.assertNotIn("private-marker", (out / name).read_text(encoding="utf-8"))
            self.assertEqual(json.loads((out / "graph.json").read_text(encoding="utf-8")), self.graph)
            with self.assertRaises(FileExistsError):
                export(out)


if __name__ == "__main__":
    unittest.main()
