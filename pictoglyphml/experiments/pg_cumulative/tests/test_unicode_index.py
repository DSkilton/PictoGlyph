import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pictoglyphml.experiments.pg_cumulative import store, unicode_index


class DependencyTests(unittest.TestCase):
    def test_optional_package_only_required_for_broad_index(self):
        with patch.dict("sys.modules", {"fontTools":None}), self.assertRaisesRegex(RuntimeError, "fonttools"):
            unicode_index._tables()


@unittest.skipUnless(importlib.util.find_spec("fontTools"), "Install fonttools for the optional Unicode inventory")
class UnicodeTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.g = store.Graph(Path(d.name)/"graph.sqlite3")
        self.addCleanup(self.g.db.close)

    def test_scripts_general_categories_exclusions_and_audit(self):
        sample = "Aि१፡⠁𓀀"
        report = unicode_index._index(self.g, map(ord, sample+" /1\u0301\u0378\ue000\ud800\u200e\U0010ffff"))
        self.assertEqual(report["characters"], len(sample))
        self.assertEqual(report["scripts"]["Devanagari"], 2)
        self.assertEqual({key[0] for key in report["categories"]}, set("LMNPS"))
        self.assertTrue(report["unicode_version"] and report["fonttools_version"])
        self.assertFalse(report["training_approved"] or report["reserved_test_evaluated"])
        self.assertIn("sign:egyptian-hieroglyphic:U+13000", self.g.ids)
        self.assertEqual(self.g.db.execute("SELECT count(*) FROM edge").fetchone()[0], len(sample))
        second = unicode_index._index(self.g, map(ord, sample))
        self.assertEqual(second["added_characters"], 0)
        self.assertEqual(second["assignments_sha256"], report["assignments_sha256"])

    def test_script_identity_excludes_language_and_historical_inferences(self):
        report = unicode_index._index(self.g,map(ord,"漢𐌀𗀀"))
        self.assertEqual(report["scripts"], {"Han":1, "Old Italic":1, "Tangut":1})
        self.assertNotIn("pgkeys:script:han", self.g.ids)
        self.assertNotIn("pgkeys:script:etruscan", self.g.ids)
        for (raw,) in self.g.db.execute("SELECT body FROM description"):
            self.assertNotIn("language", json.loads(raw))

    def test_shared_codepoint_reuses_sign_and_preserves_provenance(self):
        sid, uid = "pgkeys:script:coptic", "sign:coptic:U+2C81"
        self.g.node(sid,"script","Coptic alphabet","seed")
        self.g.node(uid,"sign","attested record","seed")
        self.g.edge(uid,"in_script",sid,"seed")
        result = unicode_index._index(self.g,[0x2C81])
        self.assertEqual(result["reused_characters"],1)
        self.assertEqual(result["added_characters"],0)
        self.assertEqual(result["scripts"],{"Coptic alphabet":1})
        self.assertEqual(self.g.db.execute("SELECT label FROM node WHERE uid=?",(uid,)).fetchone()[0],"attested record")
        self.assertEqual(self.g.db.execute("SELECT count(*) FROM edge").fetchone()[0],1)
        self.assertEqual(self.g.db.execute("SELECT count(*) FROM evidence").fetchone()[0],2)
