from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_image_library import context, model


def dataset():
    keys = ("litterarum", "greek")
    info = dict(names={k: k for k in keys}, tokens={k: ["a", "b"] for k in keys}, records={})
    splits = {}
    for i, split in enumerate(("train", "calibration", "validation")):
        latin = [dict(parent=split, sequence="line", position=j) for j in (0, 1, 3, 4)]
        info["records"][split] = {"litterarum": latin, "greek": [dict(parent=f"{split}-{k}") for k in range(4)]}
        splits[split] = {k: (np.full((4, 576), 20+i, dtype=np.uint8), np.array([0, 1, 0, 1])) for k in keys}
    return splits, info


class EvidenceTests(unittest.TestCase):
    def test_adjacency_respects_parent_line_and_gaps(self):
        rows = [dict(parent=p, sequence=q, position=n) for p, q, n in (
            ("a", "x", 1), ("a", "x", 0), ("a", "x", 3), ("b", "x", 4), ("b", "y", 5))]
        self.assertEqual(context.previous(rows), {0: 1})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            context.previous(rows + rows[:1])

    def test_graph_uses_training_only_and_keeps_alphabet_ownership(self):
        splits, info = dataset()
        graph = context.topology(splits, info, {})
        self.assertEqual(graph["owner"], [0, 0, 1, 1])
        self.assertEqual([v["n"] for v in graph["nodes"]], [2, 2, 2, 2])
        self.assertEqual(graph["edges"], {"0": {"1": 2}})
        for part in ("validation", "calibration"):
            splits[part]["litterarum"][1][:] = -1
            info["records"][part]["greek"][1]["sequence"] = "new"
        self.assertEqual(context.topology(splits, info, {}), graph)

    def test_natural_pairs_and_simulation_use_different_evidence(self):
        splits, info = dataset()
        graph = context.topology(splits, info, {})
        _, script, y = context.panel(splits, info, "validation")
        pairs, ordered = context.pairing(script, "validation", info, seed=124)
        np.testing.assert_array_equal(y, [0, 1, 0, 1, 2, 3, 2, 3])
        np.testing.assert_array_equal(ordered, [0, 1, 0, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(pairs[:4], [-1, 0, -1, 2])
        self.assertEqual(sorted(pairs[4:]), [4, 5, 6, 7])
        self.assertFalse((pairs == np.arange(len(pairs))).any())
        probs = np.tile([.41, .39, .1, .1], (8, 1))
        router = np.full((8, 2), .5)
        result = context.rescore(probs, router, pairs, ordered, graph, 1.)
        np.testing.assert_allclose(result[~ordered], probs[~ordered])
        np.testing.assert_array_equal(result[ordered].argmax(1), [1, 1])
        np.testing.assert_allclose(result.sum(1), 1)
        np.testing.assert_array_equal(context.rescore(probs, router, pairs, ordered, graph, 0.), probs)

    def test_tied_scores_zero_mass_unknowns_and_empty_slice(self):
        scores = np.array([[.25]*4]*4 + [[.5, .5, 0., 0.]])
        y = np.array([0, 2, 3, -1, 2])
        baseline = np.array([False, True, False, False, False])
        self.assertEqual(context._score(scores, y, baseline),
                         dict(n=5, top1=.2, top3=.4, fixed=1, broken=1))
        self.assertEqual(context._score(scores, y, baseline, y == 0),
                         dict(n=1, top1=1., top3=1., fixed=1, broken=0))
        self.assertEqual(context._score(scores, y, baseline, y > 8),
                         dict(n=0, top1=None, top3=None, fixed=0, broken=0))

    def test_hidden_labels_cannot_change_calibration_predictions_or_mask(self):
        splits, info = dataset()
        order = list(info["names"])
        def infer(stage, x, device, *, method):
            self.assertEqual(method, "chosen")
            probs = np.array([[.8, .1, .05, .05], [.41, .39, .1, .1]] * 2 +
                             [[.1, .1, .7, .1], [.1, .1, .1, .7]] * 2)
            return probs, None, np.array([[.9, .1]] * 4 + [[.1, .9]] * 4)
        def execute():
            with tempfile.TemporaryDirectory() as name, patch.object(model, "infer", side_effect=infer) as calls:
                stage = Path(name)
                scores = context.run(splits, info, stage, dict(order=order), "cpu")
                self.assertEqual(calls.call_count, 3)
                original, damaged = [c.args[1].reshape(-1, 24, 24) for c in calls.call_args_list[1:]]
                expected = np.full((8, 24, 24), 22)
                np.testing.assert_array_equal(original, expected)
                expected[:, 8:16, 8:16] = 0
                np.testing.assert_array_equal(damaged, expected)
                with (stage / "decisions.csv").open() as f:
                    rows = list(csv.DictReader(f))
                for row in rows:
                    row.pop("target")
                return json.loads((stage / "graph.json").read_text()), rows, scores
        graph, decisions, scores = execute()
        self.assertGreater(graph["weight"], 0.)
        self.assertEqual(scores["ordered_context"]["n"], 2)
        self.assertEqual(scores["simulated_context"]["n"], 4)
        self.assertEqual(scores["context"]["fixed"], 2)
        for _, y in splits["validation"].values():
            y[:] = -1
        new_graph, new_decisions, unsupported = execute()
        self.assertEqual(new_graph, graph)
        self.assertEqual(new_decisions, decisions)
        self.assertEqual(unsupported["context"]["top3"], 0.)

    def test_p99_links_use_verified_script_language_edges(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            path = root / "registry.sqlite3"
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                CREATE TABLE node(n,uid,label,kind);
                CREATE TABLE edge(a,b,relation);
                INSERT INTO node VALUES (1,'pgkeys:script:latin','Latin alphabet','script'),
                    (2,'language:g','German','language'),(3,'language:l','Latin','language');
                INSERT INTO edge VALUES (1,2,'other'),(1,3,'writes'),(1,1,'writes');
                """)
            (root / "checksums.json").write_text(json.dumps({path.name: context.sha(path)}))
            registry = context.links(root, ["litterarum", "greek"])
            self.assertEqual(registry, {"litterarum": dict(uid="pgkeys:script:latin",
                                                         label="Latin alphabet", languages=["Latin"])})
            path.write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                context.links(root, ["litterarum"])
