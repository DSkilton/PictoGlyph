from collections import Counter
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pictoglyphml.experiments.pg_cumulative import catalogues as tables
from pictoglyphml.experiments.pg_cumulative.store import Graph
from pictoglyphml.experiments.pg_translation_keys.graph import build_graph


class CatalogueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root/"post-submission"
        self.base.mkdir()
        self.graph = Graph(self.root/"catalogues.sqlite3")
        self.db = self.graph.db
        self.addCleanup(self.db.close)
        for node in build_graph()["nodes"]:
            self.graph.node(node["id"],node["type"],node["label"],"base")

    def descriptions(self, uid):
        rows = self.db.execute("SELECT body FROM description JOIN node USING(n) WHERE uid=?", (uid,))
        return [json.loads(body) for body, in rows]

    def links(self, relation):
        rows = self.db.execute("SELECT a.uid,b.uid,body FROM edge JOIN node a ON a.n=edge.a "
                               "JOIN node b ON b.n=edge.b JOIN evidence USING(e) WHERE relation=?", (relation,))
        return {(a,b): json.loads(body) for a,b,body in rows}

    def test_reference_inventory_runs_offline_and_reports_absence(self):
        with patch.object(tables,"urlopen",side_effect=AssertionError), patch.object(tables.corpus,"fetch",side_effect=AssertionError):
            report = tables.ingest(self.graph,self.root)
        self.assertFalse(report["training_approved"])
        self.assertFalse(report["reserved_test_evaluated"])
        self.assertEqual(set(report["missing"]),set(tables.READERS)|{"maya","rosetta"})
        self.assertGreater(report["unicode"]["characters"],3000)
        self.assertIn("sign:hiragana:U+3042",self.graph.ids)
        self.assertIn("sign:coptic:U+03E2",self.graph.ids)
        self.assertNotIn("sign:greek:U+03E2",self.graph.ids)
        self.assertNotIn("sign:latin:U+005C",self.graph.ids)
        self.assertNotIn("language",self.descriptions("sign:linear-a:U+10642")[0])
        self.assertEqual(set(self.links("writes")),{("pgkeys:script:hiragana","pgkeys:language:japanese")})
        self.graph.finish(report)

    def test_linear_a_identifier_only_and_metadata(self):
        path = self.base/"sigla-corpus.json"
        docs = []
        for shelf,signs in (("HT1a",["AB81","AB81"]),("HT1b",["A81"]),("HT2",["AB1"]),("HT3",["AB3"])):
            doc = dict(id=shelf,site="HT",period="LM IB",typology="Tablet")
            doc["attestations"] = [dict(series=t.rstrip("0123456789"),number=int(t.lstrip("AB")),kind="syllable") for t in signs]
            docs.append(doc)
        path.write_text(json.dumps(dict(documents=docs)))
        tables._unicode(self.graph)
        info = tables._panel(self.graph,"linear-a",[path],"fixture",self.base)
        self.assertEqual((info["parents"],info["occurrences"]),(3,5))
        uid = "object-"+tables.fingerprint(["linear-a:HT1"])[:24]
        attrs, = self.descriptions(uid)
        self.assertEqual((attrs["site"],attrs["period"],attrs["object_type"]),("ht","lm ib","tablet"))
        self.assertNotIn("language",attrs)
        self.assertEqual(self.links("contains_sign")[uid,"sign:linear-a:AB81"]["count"],2)
        links = self.links("matches_unicode_identifier")
        self.assertIn(("sign:linear-a:AB81","sign:linear-a:U+10642"),links)
        self.assertNotIn(("sign:linear-a:A81","sign:linear-a:U+10642"),links)
        self.assertFalse(any("linear-b" in a+b for a,b in links))

    def test_coptic_development_only_and_reuse_of_unicode_id(self):
        paths = []
        for name,docs in (("train",{"a":"Ⲁⲁ","b":"ⲃ"}),("dev",{"c":"ⲁⲃ","sahidica.x":"ⲇ"})):
            path = self.base/(name+".conllu")
            path.write_text("".join(f"# newdoc id = {doc}\n# text = {text}\n" for doc,text in docs.items()))
            paths.append(path)
        tables._unicode(self.graph)
        report = tables._panel(self.graph,"coptic",paths,"fixture",self.base)
        self.assertEqual((report["observed_types"],report["parents"]),(2,3))
        self.assertEqual(len(self.descriptions("sign:coptic:U+2C81")),2)
        self.assertEqual(len(self.descriptions("sign:coptic:U+2C87")),1)
        attrs = (self.descriptions(n)[0] for n in self.graph.ids if n.startswith("object-"))
        self.assertEqual(Counter(x["split"] for x in attrs),dict(train=2,validation=1))

    def test_demotic_stays_at_word_level_and_alignments_count_once(self):
        tables._unicode(self.graph)
        data = tables.corpus.Corpus(texts={"H":{},"D":{1:[0,0]},"G":{1:[0,0]}},
            forms={"H":{},"D":{0:"Kmy"},"G":{0:"ἔτος"}},
            gold={("D","G",1):{0:{0},1:{1}},("G","D",1):{0:{0},1:{1}}},audit={})
        with patch.object(tables.corpus,"load",return_value=(b"",data,None)):
            report = tables._rosetta(self.graph,self.base/"ugarit.zip")
        d = "word:rosetta:D:"+tables.fingerprint(["Kmy"])[:24]
        g = "word:rosetta:G:"+tables.fingerprint(["ἔτος"])[:24]
        self.assertEqual(report["aligned_pairs"],1)
        self.assertEqual(self.links("editorial_alignment")[d,g]["count"],2)
        self.assertEqual(self.descriptions(d)[0]["language"],"Egyptian")
        self.assertIn((d,"pgkeys:version:rosetta-bm:2"),self.links("in_version"))
        self.assertFalse(any(k.startswith("sign:demotic:") for k in self.graph.ids))
        letters = self.links("contains_base_letter")
        self.assertIn((g,"sign:greek:U+03B5"),letters)
        self.assertEqual({a for a,_ in letters},{g})

    def test_source_check_and_no_replacement(self):
        path = self.base/"input"
        def check(p):
            tables.verify(p,"0"*64)
        with self.assertRaises(ValueError):
            tables._stage(path,lambda: b"changed",check)
        self.assertFalse(path.exists())
        path.write_bytes(b"existing")
        with self.assertRaises(ValueError):
            tables._stage(path,lambda: self.fail("attempted download"),check)
        self.assertEqual(path.read_bytes(),b"existing")
        cache = self.base/"discovery-cache-v1"
        cache.mkdir()
        (cache/"sigla-corpus.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            tables.ingest(self.graph,self.root)

    def test_maya_report_checks_audit_and_only_imports_identifiers(self):
        path = self.base/"signs.jsonl"
        entry = dict(source_table="signs",trainingDataApproved=False,databaseImportApproved=False,
                     record=dict(sign_no="1558", translation="private",image="private"))
        path.write_text(json.dumps(entry))
        summary = dict(trainingDataApproved=False,databaseImportApproved=False,table_rows={"signs":1},
                       output_hashes={path.name:tables.sha(path)})
        (self.base/"summary.json").write_text(json.dumps(summary))
        self.assertEqual(tables._maya(self.graph,self.base)["signs"],1)
        attrs, = self.descriptions("sign:maya:twkm:1558")
        self.assertEqual(attrs["script"],"Maya hieroglyphs")
        self.assertNotIn("private",str(attrs))
        self.assertNotIn("language",attrs)
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError,"Changed source"):
            tables._maya(self.graph,self.base)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"),"Maya Parquet needs PyArrow")
    def test_maya_parquet_guards(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        folder = self.base/"signs"
        folder.mkdir()
        path = folder/"train-00000-of-00001.parquet"
        for ids in (["1","2"],["1","1"],["1","?"]):
            pq.write_table(pa.table(dict(sign_no=ids, translation=ids, source_snapshot_sha256=ids,catalog_url=ids)),path)
            if ids[1]=="2":
                self.assertEqual(tables._maya_ids(folder,False)[0],ids)
                with self.assertRaisesRegex(ValueError,"SHA-256"):
                    tables._maya_ids(folder,True)
            else:
                with self.assertRaisesRegex(ValueError,"TWKM sign number"):
                    tables._maya_ids(folder,False)


if __name__=="__main__":
    unittest.main()
