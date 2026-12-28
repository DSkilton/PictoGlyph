from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from pictoglyphml.experiments.pg_cumulative import languages, registry, store
from pictoglyphml.experiments.pg_evidence_atlas import builder


class RegistryTests(unittest.TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.root = Path(context.name)
        self.base = self.root / "post-submission"
        self.base.mkdir()
        self.graph = store.Graph(self.root / "registry.sqlite3")
        self.addCleanup(self.graph.db.close)
        self.info = dict(graphs=[], skipped=[])

    def payload(self):
        stream = StringIO()
        self.graph.dump(stream)
        self.assertNotIn("<", stream.getvalue())
        return json.loads(stream.getvalue())

    def test_idempotent_edges_and_multiple_source_descriptions(self):
        g = self.graph
        label = "α</script><script>never()</script>"
        for _ in range(2):
            g.node("a", "sign", label, "first", script="Greek alphabet")
            g.node("b", "object", "Stone", "first")
            g.edge("a", "on", "b", "first", weight=.7)
        g.node("a", "sign", "alpha", "second", period="earlier")
        g.edge("a", "on", "b", "second")
        g.edge("b", "mentions", "a", "first", note=label)
        g.finish(self.info)
        self.assertEqual([self.info[k] for k in ("node", "edge", "provenance")], [2, 2, 2])
        data = self.payload()
        self.assertEqual(data["sources"], ["first", "second"])
        self.assertEqual(data["nodes"][0], ["a", "sign", label, [
            [0, {"script":"Greek alphabet"}], [1, {"period":"earlier", "alternate_label":"alpha"}]]])
        self.assertEqual(data["edges"], [[0, "on", 1, [[0, {"weight":.7}], 1]], [1, "mentions", 0, [[0, {"note":label}]]]])
        with self.assertRaises(ValueError):
            g.node("a", "language", "alpha", "first")
        with self.assertRaises(FileExistsError):
            store.Graph(self.root / "registry.sqlite3")
        with self.assertRaises(ValueError):
            store.encode({"score":float("nan")})

    def iso(self, records):
        path = self.root / "iso_639-3.json"
        path.write_text(json.dumps({"639-3":records}))
        return path

    def test_language_names_are_not_script_or_identity_links(self):
        g = self.graph
        g.node("local", "language", "Coptic", "local")
        g.node("other", "language", "COPTIC", "local")
        g.node("letters", "script", "Coptic", "local")
        path = self.iso([dict(alpha_3="cop", name="Coptic", type="E"), dict(alpha_3="grc", name="Ancient Greek", type="A")])
        result = languages.ingest(g, path)
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["sha256"], sha256(path.read_bytes()).hexdigest())
        data = self.payload()
        nodes = data["nodes"]
        matches = {(nodes[a][0], nodes[b][0]) for a, r, b, _ in data["edges"] if r == "same_label"}
        self.assertEqual(matches, {("iso639:cop", "local"), ("iso639:cop", "other")})
        self.assertFalse(any(nodes[b][1] == "script" for _, _, b, _ in data["edges"]))
        grec = next(n[3][0][1] for n in nodes if n[0] == "iso639:grc")
        self.assertEqual(grec["language_class"], "Ancient")
        self.assertFalse(grec["training_approved"])
        self.assertNotIn("script", grec)

    def test_language_input_identity_guards(self):
        item = dict(alpha_3="cop", name="Coptic", type="E")
        for records in ([dict(item, alpha_3="../")], [dict(item, name=" ")], [item, item], [item, None],
                        [dict(item,type="X")], [dict(item,name=False)], [], {"not":"records"}):
            with self.subTest(records=records), self.assertRaises(ValueError):
                languages.ingest(self.graph, self.iso(records))
        self.assertEqual(self.graph.ids,{})
        alias = self.root / "alias.json"
        alias.symlink_to(self.iso([item]))
        with self.assertRaises(ValueError):
            languages.ingest(self.graph, alias)

    def test_rosetta_sections_same_number_separate_scripts(self):
        folder = self.base / "rosetta-20261226-115950"
        folder.mkdir()
        matrix = [[1, .5], [.5, 1]]
        panel = dict(status="COMPLETE", sections=[1, 2], n=2, graphs=[matrix, matrix])
        summary = dict(status="COMPLETED_DEVELOPMENT", reserved_test_evaluated=False,
                       overlap_graphs=dict(primary=dict(HD=panel, DG=panel)))
        (folder / "summary.json").write_text(json.dumps(summary))
        registry.collect(self.graph, self.root, None, self.info)
        data = self.payload()
        nodes = data["nodes"]
        versions = {a:nodes[b][0] for a, r, b, _ in data["edges"] if r == "section_of"}
        self.assertEqual(len(versions), 6)
        for a, version in versions.items():
            attrs = nodes[a][3][0][1]
            script, language, key = {
                "Hieroglyphic Egyptian": ("Egyptian hieroglyphs", "Egyptian", 1),
                "Demotic Egyptian": ("Demotic", "Egyptian", 2),
                "Ancient Greek": ("Greek alphabet", "Ancient Greek", 3),
            }[attrs["stream"]]
            self.assertEqual(version, f"pgkeys:version:rosetta-bm:{key}")
            self.assertIn(script, attrs["script"])
            self.assertIn(language, attrs["language"])
        overlaps = [(a,b) for a, r, b, _ in data["edges"] if r == "shares_forms"]
        self.assertEqual(len(overlaps), 3)
        for a, b in overlaps:
            self.assertEqual(versions[a], versions[b])

    def test_offline_atlas_import_filters_categories_and_duplicate_graphs(self):
        atlas = self.root / "atlas.html"
        local = dict(title="Untrusted", category="Local", nodes=[dict(id="hidden", label="Test", type="local")], edges=[])
        docs = [local, builder.reference(), builder.reference()]
        atlas.write_text('<script type="application/json" id="graphs">'+store.encode(docs)+'</script>')
        registry.collect(self.graph, self.root, atlas, self.info)
        self.assertEqual(len(self.info["graphs"]), 1)
        self.assertNotIn("hidden", self.graph.ids)
        self.assertIn("pgkeys:artefact:rosetta-bm", self.graph.ids)
        atlas.write_text("<script>throw new Error()</script>")
        with self.assertRaises(ValueError):
            registry._snapshots(atlas)

    def test_reserved_and_malformed_graphs_rejected(self):
        node = dict(id="x", type="sign", label="symbol")
        doc = dict(nodes=[node], edges=[])
        for graph in (dict(doc, reserved_test_evaluated=True), dict(doc, nodes=[dict(node, split="reserved_test")]),
                      dict(doc, nodes=[dict(node, partition=" TEST ")]),
                      dict(doc, edges=[dict(source="x", target="x", relation="on", reserved=True)]),
                      dict(doc, edges=[dict(source="x", target="x", relation="on", details=[dict(split="holdout")])]),
                      dict(doc, nodes=[node,node]), dict(doc, edges=[dict(source="x", target="absent", relation="on")])):
            with self.subTest(graph=graph), self.assertRaises(ValueError):
                registry.import_graph(self.graph, graph, "fixture")
        self.assertEqual(self.graph.ids, {})

    @staticmethod
    def save(folder, name, data):
        body = store.encode(data).encode()
        digest = sha256(body).hexdigest()
        (folder / (name+".json")).write_bytes(body)
        (folder / (name+".sha256")).write_text(digest+"\n")
        return digest

    def study(self, suffix, previous=None):
        path = self.base / ("p100-p100-"+suffix)
        path.mkdir()
        arms = ["selected-17", "selected-42", "selected-73", "full"]
        sources = dict(memory=dict(plan=previous)) if previous else {}
        digest = self.save(path, "plan", dict(phases=["P100"], arms=arms, output=str(path), root=str(self.root),
                                              reserved_test_evaluated=False, public_only=True, sources=sources))
        for arm in arms:
            folder = path / ("P100-"+arm)
            folder.mkdir()
            file = folder / "weights.npz"
            file.write_bytes(b"fixture bytes")
            row = dict(dataset="linear-a-testcase", method="baseline", metric="top1", value=.4, n=10)
            self.save(folder, "results", dict(phase="P100", arm=arm, plan_sha256=digest, reserved_test_evaluated=False,
                                             checksums={file.name:sha256(file.read_bytes()).hexdigest()}, rows=[row]))
        return path, digest

    def test_verified_training_lineage_and_tamper_detection(self):
        _, first = self.study("001")
        _, second = self.study("002", previous=first)
        path, bad = self.study("003")
        (path / "P100-full" / "weights.npz").write_bytes(b"changed")
        registry.collect(self.graph, self.root, None, self.info)
        self.graph.finish(self.info)
        self.assertEqual(self.info["run"], 2)
        self.assertEqual(self.info["artifact"], 8)
        self.assertEqual(self.info["types"]["checkpoint"], 1)
        self.assertNotIn("plan:"+bad, self.graph.ids)
        self.assertTrue(self.info["skipped"])
        data = self.payload()
        nodes = data["nodes"]
        lineage = [(nodes[a][0], nodes[b][0]) for a,r,b,_ in data["edges"] if r == "reuses_training_memory"]
        self.assertEqual(lineage, [("plan:"+second, "plan:"+first)])

    def test_arm_and_symlink_guards_before_registration(self):
        path, _ = self.study("001")
        plan = json.loads((path/"plan.json").read_text())
        for changes in (dict(phases=["P100/../../elsewhere"]), dict(arms=["../../../full"]), dict(arms=["full","full"])):
            self.save(path, "plan", dict(plan,**changes))
            with self.assertRaisesRegex(ValueError,"design"):
                registry._register(self.graph, path)
        self.save(path,"plan",plan)
        file = path / "P100-full" / "weights.npz"
        external = file.rename(self.root / file.name)
        file.symlink_to(external)
        with self.assertRaisesRegex(ValueError,"linked"):
            registry._register(self.graph, path)
        self.assertFalse(self.graph.ids)

    def test_failed_study_restores_tables_and_identifier_indices(self):
        path, digest = self.study("001")
        folder = path / "P100-full"
        item = json.loads((folder/"results.json").read_text())
        item["rows"] = [dict(dataset="invalid", value=float("nan"))]
        raw = json.dumps(item).encode()
        (folder/"results.json").write_bytes(raw)
        (folder/"results.sha256").write_text(sha256(raw).hexdigest())
        with self.assertRaises(ValueError):
            registry._register(self.graph, path)
        self.assertEqual(self.payload(), {"sources":[], "nodes":[], "edges":[]})
        self.assertFalse(self.graph.ids)
        self.assertFalse(self.graph.sources)
        for table in ("run", "artifact", "node", "edge", "provenance"):
            self.assertEqual(self.graph.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0],0)
        item["rows"] = [dict(dataset="repaired",value=.5)]
        self.save(folder,"results",item)
        registry._register(self.graph, path)
        self.assertEqual(self.graph.ids["plan:"+digest],1)
        self.assertEqual(self.payload()["nodes"][0][0],"plan:"+digest)

    def test_catalogue_matches_link_without_inferring_identity(self):
        g = self.graph
        g.node("subject", "subject", "KU-RO", "A", script=["Linear A"])
        g.node("indus", "subject", "KU-RO", "B", script="Indus signs")
        g.node("pair", "pattern", "AB81 → AB2", "A", script="Linear A", catalogue="KU → RO")
        g.node("another", "subject", "KU", "A", script="Linear A")
        for code in ("A100", "A101"):
            g.node("sign:linear-a:"+code, "sign", code, "A", script="Linear A", catalogue="KU")
        g.node("pgkeys:script:linear-a", "script", "Linear A", "C")
        g.node("plan:abc:0", "score", "masked", "D", script="Linear A")
        self.assertEqual(registry.bridges(g), {"script_scores":1,"label_matches":1})
        edges = self.payload()["edges"]
        self.assertEqual({(a,r,b) for a,r,b,_ in edges}, {(0,"matches_catalogue_label",2),(7,"evaluated_on_script",6)})


if __name__=="__main__":
    unittest.main()
