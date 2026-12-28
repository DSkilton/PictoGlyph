import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.experiments.pg_accounting_research import blind, graph, report, view


class GraphTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.group = "linear-a:HT 9"
        self.record = dict(group=self.group, meta={"site": "Example"})
        self.item = dict(subject="sign", claim="proposed rule", detail="</script><bad>", alternative="other rule",
                         group=self.group, relation="supports")
        self.result = {}

    def insert(self, phase, arm, observations):
        folder = f"{phase}-{arm}"
        stage = self.root / folder
        stage.mkdir()
        (stage / "audit.json").write_text(json.dumps(dict(observations=observations)))
        with patch("pictoglyphml.experiments.pg_hypothesis_research.graph.cohort", return_value=([], [self.record])):
            graph.bind(stage, {"linear-a": []}, arm)
        self.result[folder] = dict(phase=phase, arm=arm, checksums={"audit.json": "hash", "witnesses.json": "id"})

    def test_reused_objects_mixed_evidence_and_escaping(self):
        self.insert("P83", "full", [self.item, dict(self.item, relation="challenges")])
        self.insert("P83", "selected-17", [self.item])
        self.insert("P84", "full", [self.item])
        net, claims, cases = graph.build(self.root, self.result, "plan")
        nodes = {n["id"]: n for n in net["nodes"]}
        self.assertTrue(all(e["source"] in nodes and e["target"] in nodes for e in net["edges"]))
        self.assertEqual(sum(n["type"] == "object" for n in nodes.values()), 1)
        self.assertEqual([c["validation_objects"] for c in claims], [1, 1, 1])
        self.assertEqual(claims[0]["mixed"], 1)
        self.assertEqual(sum(e["relation"] == "uses" for e in net["edges"]), 4)
        progress = dict(completed=3, planned=32, graph_nodes=10, graph_edges=20, blocked_rows=0, unpaired_rows=0)
        page = view.render({"public_only": True}, progress, [], claims, cases, net, report.diagnostics(self.root, self.result))
        self.assertNotIn("</script><bad>", page)
        self.assertIn("P83–P90", page)
        self.assertNotIn("P75–P82", page)

    def test_bad_witnesses_and_conflicting_ranks(self):
        for index, change in enumerate([dict(split="test"), dict(split="train"), dict(group="missing"), dict(alternative="")]):
            with self.assertRaises(ValueError):
                self.insert(f"P{83+index}", "full", [dict(self.item, **change)])
        item = dict(opaque_id=33, rank=1, exact_objects=3, training_n=5, recurrent=True)
        with self.assertRaisesRegex(ValueError, "frozen"):
            graph._markers(dict(candidates=[dict(item, rank=2)]), [item], "", None, None)

    def test_shuffle_counts_unique_tablets_and_considers_all_candidates(self):
        cases = [dict(marker=m, group=g, last=True, qualifier=(), exact=True)
                 for m, g in [(5,"A"), (5,"A"), (9,"B"), (9,"A")]]
        results = blind._max_support(cases)
        self.assertEqual(results["observed"], 2)
        self.assertEqual(results["draws"], results["at_least"])
        self.assertEqual(results, blind._max_support([dict(r, marker=r["marker"]+1) for r in cases]))
