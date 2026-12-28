from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from pictoglyphml.experiments.pg_cumulative import snapshot
from pictoglyphml.experiments.pg_translation_keys.graph import build_graph
from pictoglyphml.experiments.pg_translation_keys.snapshot import write_snapshot


class Projection:
    def __init__(self):
        self.ids, self.edges = {}, []

    def node(self, uid, kind, label, source, **attrs):
        if uid in self.ids:
            raise ValueError("Duplicate")
        self.ids[uid] = dict(kind=kind,label=label,source=source,**attrs)

    def edge(self, source_id, relation, target_id, source, **attrs):
        if source_id not in self.ids or target_id not in self.ids:
            raise ValueError("Dangling")
        self.edges.append((source_id,relation,target_id,source,attrs))


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.path = Path(context.name)/"keys #1.sqlite3"
        self.graph = Projection()

    def fixture(self, nodes, edges):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                CREATE TABLE node(id TEXT PRIMARY KEY,kind TEXT,properties TEXT);
                CREATE TABLE edge(source TEXT,relation TEXT,target TEXT,properties TEXT);
            """)
            db.executemany("INSERT INTO node VALUES(?,?,?)",[(a,b,json.dumps(c)) for a,b,c in nodes])
            db.executemany("INSERT INTO edge VALUES(?,?,?,?)",[(a,b,c,json.dumps(d)) for a,b,c,d in edges])

    def test_catalogue_identity_language_script_and_integrity(self):
        ref = build_graph()
        write_snapshot(self.path,ref)
        original = self.path.read_bytes()
        result = snapshot.ingest(self.graph,self.path)
        self.assertEqual(original,self.path.read_bytes())
        self.assertEqual(result["sha256"],sha256(original).hexdigest())
        self.assertEqual({n["id"]:n["label"] for n in ref["nodes"]},{k:n["label"] for k,n in self.graph.ids.items()})
        self.assertCountEqual([(e["source"],e["type"],e["target"]) for e in ref["edges"]],[e[:3] for e in self.graph.edges])
        stone = self.graph.ids["pgkeys:artefact:rosetta-bm"]
        self.assertEqual(stone["language"],["Ancient Greek","Egyptian"])
        self.assertIn("Demotic",stone["script"])
        self.assertEqual(self.graph.ids["pgkeys:version:rosetta-bm:2"]["language"],"Egyptian")
        self.assertFalse(result["training_approved"] or result["reserved_test_evaluated"])

    def test_observation_facets_are_attested_and_display_safe(self):
        self.fixture([
            ("doc","Manuscript",dict(group="Book α",partition="validation",site="London")),
            ("obs","ObservationReference",dict(record_id="do-not-show",partition="validation",image_path="/private/path")),
            ("material","MetadataAssertion",dict(field="material",value="clay",reviewer="do-not-show")),
            ("place","MetadataAssertion",dict(field="site",value="Oxford")),
            ("evidence","ContextEvidence",dict(text="do-not-show")),
            ("/secret/path","PublisherLabel",dict(label="safe",image_path="/private")),
            ("prediction","Prediction",dict(agrees_with_publisher=False,method="soft_gate",comment="do-not-show")),
            ("review","HumanReview",dict(label="do-not-show",reviewer="do-not-show")),
            ("other","Manuscript",dict(group="Elsewhere",partition="train")),
        ],[
            ("doc","HAS_ASSERTION","material",{}),("doc","HAS_ASSERTION","place",{}),
            ("material","SUPPORTED_BY","evidence",{}),("obs","OCCURS_IN","doc",{}),
            ("obs","HAS_PUBLISHER_LABEL","/secret/path",dict(weight=.4,evidence="do-not-show")),
            ("review","REVIEWS","obs",{}),("other","HAS_REPORTED_MATERIAL","material",dict(private=True)),
        ])
        snapshot.ingest(self.graph,self.path)
        obs = self.graph.ids["kg:obs"]
        public = json.dumps([self.graph.ids,self.graph.edges])
        for text in ("do-not-show","private","secret","path","reviewer"):
            self.assertNotIn(text,public)
        self.assertEqual(obs["site"],["London","Oxford"])
        self.assertEqual(obs["material"],"clay")
        self.assertEqual(obs["split"],"validation")
        self.assertNotIn("material",self.graph.ids["kg:other"])
        self.assertIn(.4,[e[4].get("weight") for e in self.graph.edges])

    def test_skips_protected_partitions_and_derived_predictions(self):
        self.fixture([
            ("doc","Manuscript",dict(split="test")),("obs","ObservationReference",{}),("variant","EvaluationVariant",{}),
            ("pred","Prediction",{}),("old","Prediction",dict(reserved=True)),("closed","sign",dict(visibility="private")),
            ("held","sign",dict(partition="unrecognised")),("other","sign",dict(label="safe")),
            ("second","sign",dict(label="safe")),("invalid","sign",None),
        ],[
            ("variant","HAS_PREDICTION","pred",{}),("variant","DERIVED_FROM","obs",{}),
            ("obs","OCCURS_IN","doc",{}),("pred","PREDICTED_AS","other",{}),("second","calls","other",dict(split="test")),
        ])
        result = snapshot.ingest(self.graph,self.path)
        self.assertEqual(set(self.graph.ids),{"kg:other","kg:second"})
        self.assertEqual(result["skipped_nodes"],8)
        self.assertEqual(result["skipped_edges"],5)

    def test_unicode_links_require_same_codepoint_and_never_assign_language(self):
        self.graph.node("sign:greek:U+03B1","sign","α","Unicode")
        self.fixture([
            ("alpha","UnicodeCharacterCandidate",dict(codepoint="U+03B1",general_category="Ll",script="Greek")),
            ("beta","UnicodeCharacterCandidate",dict(codepoint="U+03B2",general_category="Ll")),
            ("greek","UnicodeScriptProperty",dict(name="Greek",not_language_assignment=True)),
            ("coptic","UnicodeScriptProperty",dict(name="Coptic")),
        ],[
            ("alpha","HAS_UNICODE_SCRIPT","greek",{}),("beta","HAS_UNICODE_SCRIPT","greek",{}),
            ("alpha","HAS_UNICODE_SCRIPT_EXTENSION","coptic",{}),
        ])
        result = snapshot.ingest(self.graph,self.path)
        self.assertEqual(self.graph.ids["kg:alpha"]["glyph"],"α")
        self.assertEqual(self.graph.ids["kg:alpha"]["script"],"Greek alphabet")
        self.assertEqual(self.graph.ids["kg:beta"]["script"],"Greek alphabet")
        self.assertNotIn("language",self.graph.ids["kg:alpha"])
        self.assertEqual(result["bridges"],1)
        self.assertEqual(result["edges"],3)

    def test_linguistic_candidate_relations_remain_provisional(self):
        self.fixture([
            ("doc","TranslationKeyArtefactCandidate",dict(label="Stone")),
            ("ins","InscriptionCandidate",dict(label="Stone / version")),
            ("egy","LanguageCandidate",dict(label="Egyptian")),
            ("dem","ScriptCandidate",dict(label="Demotic")),
            ("modern","ModernPublisherLabelReference",dict(train_rows=3,material_counts={"paper":2,"wood":1})),
            ("alpha","UnicodeCharacterCandidate",dict(codepoint="U+03B1",general_category="Ll",script="Greek")),
        ],[
            ("doc","HAS_REPORTED_INSCRIPTION","ins",{}),("ins","HAS_REPORTED_LANGUAGE","egy",{}),
            ("ins","HAS_REPORTED_SCRIPT","dem",{}),
            ("modern","CANDIDATE_REVIEWED_UNICODE_MAPPING","alpha",dict(status="PENDING_NAMESPACE_AND_REVIEW_VALIDATION")),
        ])
        snapshot.ingest(self.graph,self.path)
        self.assertEqual(self.graph.ids["kg:doc"]["script"],"Demotic")
        self.assertEqual(self.graph.ids["kg:ins"]["label"],"Egyptian · Demotic")
        self.assertEqual(self.graph.ids["kg:modern"]["material"],["paper","wood"])
        self.assertNotIn("script",self.graph.ids["kg:modern"])
        self.assertEqual(self.graph.edges[-1][-1]["status"],"PENDING_NAMESPACE_AND_REVIEW_VALIDATION")

    def test_reject_unsafe_files_and_reference_conflicts(self):
        self.fixture([("pgkeys:script:greek","script",dict(label="False"))],[])
        with self.assertRaisesRegex(ValueError,"catalogue"):
            snapshot.ingest(self.graph,self.path)
        link = self.path.parent/"alias"
        link.symlink_to(self.path)
        with self.assertRaises(ValueError):
            snapshot.ingest(self.graph,link)
        Path(str(self.path)+"-wal").touch()
        with self.assertRaisesRegex(ValueError,"WAL"):
            snapshot.ingest(self.graph,self.path)

    def test_constant_scan_and_changed_input(self):
        self.fixture([(f"n{i}","sign",dict(label=str(i))) for i in range(1300)],
                     [(f"n{i}","next",f"n{i+1}",{}) for i in range(1299)])
        statements = []
        with closing(sqlite3.connect(self.path)) as db:
            db.set_trace_callback(statements.append)
            result = snapshot._import(self.graph,db)
        self.assertEqual(result["edges"],1299)
        self.assertLessEqual(len(statements),5)
        with patch.object(snapshot,"_stamp",side_effect=[(1,2,3,4),(1,2,3,5)]):
            with self.assertRaisesRegex(ValueError,"changed"):
                snapshot.ingest(Projection(),self.path)
