import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_hypothesis_research import graph, metadata, view


class GraphTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.g = "linear-a:HT 1"
        self.item = dict(subject="sign", claim="proposed rule", detail="description", alternative="other rule",
                         group=self.g, relation="supports")
        self.record = dict(group=self.g, meta={"site": "Example"})
        self.result = {}

    def insert(self, phase, arm, observations):
        folder = f"{phase}-{arm}"
        stage = self.root / folder
        stage.mkdir()
        (stage / "audit.json").write_text(json.dumps(dict(observations=observations)))
        with patch.object(graph, "cohort", return_value=([], [self.record])):
            graph.bind(stage, {"linear-a": []}, arm)
        self.result[folder] = dict(phase=phase, arm=arm, checksums={"audit.json": "hash", "witnesses.json": "hash"})

    def test_shared_objects_mixed_and_independent_run_counts(self):
        self.insert("P75", "full", [self.item, self.item, dict(self.item, relation="challenges")])
        self.insert("P75", "selected-17", [self.item])
        self.insert("P76", "full", [dict(self.item, relation="inconclusive")])
        net, claims, cases = graph.build(self.root, self.result, "plan")
        nodes = {n["id"]: n for n in net["nodes"]}
        self.assertTrue(all(e["source"] in nodes and e["target"] in nodes for e in net["edges"]))
        self.assertEqual(sum(n["type"]=="object" for n in nodes.values()), 1)
        self.assertEqual(sum(n["type"]=="claim" for n in nodes.values()), 2)
        self.assertEqual(len(cases), 5)
        self.assertEqual([c["validation_objects"] for c in claims], [1, 1, 1])
        self.assertEqual([c["mixed"] for c in claims], [1, 0, 0])
        self.assertEqual([c["supports"] for c in claims], [0, 1, 0])
        self.assertEqual(claims[-1]["inconclusive"], 1)
        self.assertTrue(any(n.get("field")=="site" and n["label"]=="Example" for n in nodes.values()))
        self.assertEqual(sum(e["relation"]=="alternative" for e in net["edges"]), 5)
        self.assertEqual(net["plan_sha256"], "plan")

    def test_wrong_split_unverified_parent_and_incomplete_statement(self):
        for change in [dict(split="test"), dict(split="train"), dict(relation="certain"), dict(group="unseen"),
                       dict(related_groups=[None]), dict(related_groups=["other"]), dict(alternative="")]:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                stage = Path(tmp)
                (stage / "note.json").write_text(json.dumps(dict(observations=[dict(self.item, **change)])))
                with patch.object(graph, "cohort", return_value=([], [self.record])), self.assertRaises(ValueError):
                    graph.bind(stage, {"linear-a":[]}, "full")

    def test_training_only_and_multiple_examples_for_one_pair(self):
        note = dict(split="train", relation="supports", groups=["x","y"])
        claim = dict(phase="P82", corpus="coptic")
        self.assertEqual(graph._summary(claim, [note])["validation_objects"], 0)
        self.assertEqual(graph._summary(claim, [note])["confidence"], "training evidence only")
        result = graph._summary(claim, [dict(note, split="validation")])
        self.assertEqual(result["validation_objects"], 2)
        self.assertEqual(result["confidence"], "one pair comparison")

    def test_embedded_payload_is_data(self):
        hostile = "</script><script>throw 42</script>"
        self.insert("P75", "full", [dict(self.item, subject=hostile)])
        net, claims, cases = graph.build(self.root, self.result, "plan")
        page = view.render(dict(public_only=True), dict(completed=1, planned=32, graph_nodes=9, graph_edges=12,
                           blocked_rows=0, unpaired_rows=0), [], claims, cases, net, [hostile])
        self.assertNotIn(hostile, page)
        data = json.loads(page.split('id="payload">')[1].split('</script>')[0])
        self.assertEqual(data["claims"][0]["subject"], hostile)


class MetadataTests(unittest.TestCase):
    fields = ("site", "period", "material")

    def setUp(self):
        self.train = [dict(group=str(i), target=str(i%2), features={"site":str(i%2)}) for i in range(18)]
        self.held = [dict(group="new", target="0", features={"site":"0"}),
                     dict(group="new2", target="new", features={"site":"?"})]

    def test_visible_neighbours_respect_boundaries(self):
        rows = [dict(group="a", meta=dict(site="x", material=None), sequences=["ab", "c"])]
        a, b, c = [q["features"] for q in metadata._greek(rows)]
        self.assertEqual(a["following"], "b")
        self.assertNotIn("following", b)
        self.assertNotIn("previous", c)
        self.assertNotIn("material", c)
        self.assertFalse("target" in a)

    def test_unknowns_abstain_relabelling_does_not_change_scores(self):
        def design(held):
            return metadata._design(self.train, held, self.fields, "cpu", False)
        vocab, base, terms = design(self.held)
        changed, other, terms2 = design([dict(q, target="unseen") for q in self.held])
        self.assertEqual(vocab, changed)
        self.assertNotIn("new", vocab)
        np.testing.assert_array_equal(base, other)
        for key in terms:
            np.testing.assert_array_equal(terms[key], terms2[key])
            self.assertTrue((terms[key][1] == 0).all())
        values, unseen = metadata._credits(self.train, self.held, self.fields, {"site": ("site",), "base": ()}, "cpu")
        self.assertEqual(unseen, 1)
        self.assertEqual(values["site"].tolist(), [1.,0.])
        self.assertEqual(values["base"].tolist(), [.5,0.])
        with self.assertRaisesRegex(ValueError, "Shared"):
            design(self.train[:1])

    def test_training_selection_folds_and_blocked_data(self):
        with self.assertRaisesRegex(ValueError, "six"):
            metadata._select(self.train[:5], self.fields, "cpu")
        chosen = metadata._select(self.train * 2, self.fields, "cpu")
        self.assertEqual(chosen["selected"], ("site",))
        self.assertEqual(len(chosen["folds"]), 18)
        self.assertEqual(set(chosen["folds"].values()), {0,1,2})
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            def run(group):
                return metadata._panel("panel", group, self.held, self.fields, "cpu", stage)
            self.assertTrue(all(r["status"]=="BLOCKED_DATA" for r in run(self.train[:3])))
            rows = run(self.train)
            self.assertEqual(len({r["eval_sha256"] for r in rows}), 1)
            audit = json.loads((stage / "p81-panel.json").read_text())
            self.assertEqual(audit["unsupported"], 1)
            self.assertEqual({o["relation"] for o in audit["observations"]}, {"supports","inconclusive"})
            self.assertEqual(set(audit["fit"]["folds"]), {q["group"] for q in self.train})
