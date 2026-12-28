import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pictoglyphml.experiments.pg_cumulative.store import Graph
from pictoglyphml.experiments.pg_graph_research import atlas, evidence, results_view


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.results = {}

    def save(self, phase, arm, **payload):
        key = phase+"-"+arm
        path = self.root/key
        path.mkdir()
        name = phase.lower()+".json"
        (path/name).write_text(json.dumps(dict(payload, arm=arm, reserved_test_evaluated=False)))
        self.results[key] = dict(checksums={name:"mock"})

    def test_stability_is_distance_sensitive_and_escaped(self):
        pattern = dict(signs=["alpha", "<test>"], distance=1, kind="ordered", train=4, expected=2, p_max=.1,
                       validation=1, validation_expected=.2, validation_p_max=.2, training_parents=["<unsafe>"],
                       validation_parents=[], survives=False, against_evidence=["Small sample"])
        for arm, distance in (("full",1), ("selected-17",1), ("selected-42",2)):
            self.save("P113", arm, scripts={"linear-b":dict(status="COMPLETE", patterns=[dict(pattern, distance=distance)])})
        [(name, chosen)] = evidence.patterns(self.root, self.results, "P113")
        self.assertEqual(chosen["selected_nominations"], 1)
        page = results_view._claims(self.root, self.results)
        self.assertNotIn("<test>", page)
        self.assertIn("&lt;unsafe&gt;", page)
        [(_, _, _, attrs)] = evidence.proposals(self.root, self.results)
        self.assertEqual(attrs["pattern_type"], "ordered")
        self.assertNotIn("kind", attrs)

    def test_no_direct_sign_equivalence_or_private_training(self):
        left, right = "linear-a", "indus"
        example = dict(left_sign="AB1", right_sign="P123")
        self.save("P108", "full", pairs=[dict(left=left, right=right, top=example)])
        g = Graph(self.root/"graph")
        self.addCleanup(g.db.close)
        fit = g.node("plan:d:P108-full","fit","P108","study")
        a = g.node(evidence.sign(left,"AB1"),"sign","AB1","A")
        with self.assertRaisesRegex(ValueError, "endpoint"):
            atlas._attach(g, self.root, self.results, "d")
        b = g.node(evidence.sign(right,"P123"),"sign","P123","B")
        self.assertEqual(atlas._attach(g, self.root, self.results, "d"), 1)
        edges = g.db.execute("SELECT a,relation,b FROM edge ORDER BY e").fetchall()
        node = edges[0][2]
        self.assertEqual(edges, [(g.ids[fit],"nominated",node), (node,"left_sign",g.ids[a]), (node,"right_sign",g.ids[b])])
        attrs = json.loads(g.db.execute("SELECT body FROM description WHERE n=?", (node,)).fetchone()[0])
        self.assertIs(attrs["training_approved"], False)
        self.assertEqual(attrs["outcome"], "structural comparison only")
        with self.assertRaisesRegex(ValueError, "Duplicated"):
            atlas._attach(g, self.root, self.results, "d")

    def test_blocked_periods_and_unknown_editorial_examples(self):
        self.save("P110", "full", scripts={"linear-b":dict(status="BLOCKED_DATA", patterns=[dict(kind="period")])})
        item = dict(credit=None, source_uid="a", target_uid="b", source_form="a", target_form="b")
        self.save("P111", "full", directions={"DG":dict(top=item)})
        [(phase, _, links, attrs)] = evidence.proposals(self.root, self.results)
        self.assertEqual((phase, links, attrs["outcome"]), ("P111",[("source_form","a"),("target_form","b")],"no editorial judgement"))
