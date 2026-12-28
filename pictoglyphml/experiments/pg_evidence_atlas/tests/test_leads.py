from collections import Counter
from itertools import pairwise
import unittest

import numpy as np

from pictoglyphml.experiments.pg_evidence_atlas import leads


def fixture():
    training = [dict(group=f"linear-a:T{i}", split="train", ordered=True, sequences=[["AB1", "AB2"]])
                for i in range(4)]
    return training + [dict(group="linear-a:T4", split="validation", ordered=True, sequences=[["AB1", "AB2"]])]


class PairTests(unittest.TestCase):
    def test_maximum_repeats_search_across_all_pairs_and_counts_parents(self):
        data = [("A", [[0, 1, 0, 1], [0, 1]]), ("B", [[1, 0, 1], [0], [1]]), ("C", [[0, 2, 1]])]
        trials = [Counter() for _ in range(50)]
        rng = np.random.default_rng(112)
        for _, runs in data:
            seen = [set() for _ in trials]
            for run in runs:
                if len(run) < 2:
                    continue
                for target, seq in zip(seen, [run, *rng.permuted(np.tile(run, (49, 1)), axis=1)]):
                    target.update(int(a * 3 + b) for a, b in pairwise(seq))
            for trial, pairs in zip(trials, seen):
                trial.update(pairs)
        totals = sum(trials, Counter())
        maxima = [max([0] + [50*t[p] - totals[p] for p in totals]) for t in trials[1:]]
        result = leads._scores(data, 3, 49, 112)
        self.assertEqual(result.keys(), trials[0].keys())
        self.assertEqual(result[1]["hits"], 2)
        for k, item in result.items():
            self.assertAlmostEqual(item["expected"], (totals[k] - trials[0][k]) / 49)
            self.assertEqual(item["score"], 50*trials[0][k] - totals[k])
            self.assertEqual(item["max_exceedances"], sum(m >= item["score"] for m in maxima))

    def test_never_join_gaps_or_drop_unseen_validation_signs(self):
        rows = fixture()
        rows[-1]["sequences"] = [["AB1"], ["AB2"], ["AB1", "NEW", "AB2"]]
        data = leads._graph(rows, draws=99)
        self.assertEqual(data["observed_pairs"], 1)
        self.assertEqual(data["nodes"][0]["validation"], 0)
        self.assertEqual(data["signs"], 2)
        rows[-1]["sequences"] = [["AB1"], ["AB2"]]
        replay = leads._graph(rows, draws=99)
        self.assertEqual(replay["shortlist_sha256"], data["shortlist_sha256"])
        self.assertEqual(replay["nodes"][0]["validation"], 0)

    def test_relabelling_and_validation_cannot_change_training(self):
        original = leads._graph(fixture(), draws=99)
        rows = fixture()
        for row in rows:
            row["sequences"] = [["ZZ", "AA"]]
        rows[-1]["sequences"] = [["AA", "ZZ"]]
        changed = leads._graph(rows[::-1], draws=99)
        self.assertEqual(original["shortlist_sha256"], changed["shortlist_sha256"])
        self.assertEqual((original["nodes"][0]["validation"], changed["nodes"][0]["validation"]), (1, 0))
        self.assertEqual(changed["nodes"][0]["label"], "ZZ → AA")
        self.assertEqual(original["nodes"][0]["train"], 4)

    def test_no_candidate_with_positive_excess(self):
        rows = fixture()
        for row in rows:
            row["sequences"] = [["AB1", "AB1"]]
        graph = leads._graph(rows, draws=9)
        self.assertEqual(graph["nodes"], [])
        self.assertEqual(graph["edges"], [])

    def test_tied_excesses_kept_and_zero_excluded(self):
        scores = {i: dict(score=v) for i, v in enumerate([0, -1, 2, 4, 2, 2, 1])}
        self.assertEqual([x["rank"] for x in leads._select(scores, 2).values()], [1, 2, 2, 2])
        self.assertEqual(len(leads._select(scores, 8)), 5)

    def test_reject_reused_parents_reserved_and_unordered(self):
        for change in (dict(group="linear-a:T0"), dict(group=""), dict(split="test"), dict(ordered=False), dict(sequences=[[]])):
            rows = fixture()
            rows[-1].update(change)
            with self.assertRaises(ValueError):
                leads._graph(rows, draws=9)

    def test_word_annotations_added_after_scoring(self):
        data = leads._graph(fixture(), draws=99)
        row = [dict(series="AB", number=n, sign=str(n), kind="syllable", word=0) for n in (1, 2, 3)]
        docs = {f"linear-a:T{i}": [{"attestations": row[:2] if i < 2 else row}] for i in range(5)}
        leads._annotate(data, docs)
        self.assertEqual(data["nodes"][0]["catalogue"], "1 → 2")
        self.assertIn("2 of 5", data["nodes"][0]["word_spans"])
        self.assertEqual(data["nodes"][0]["train"], 4)
        self.assertEqual(data["edges"][-1]["evidence"], "within longer word")

    def test_site_audit_conditions_on_opportunities_and_does_not_change_selection(self):
        rows = fixture()
        rows[-1]["sequences"] = [["AB1"], ["AB2"]]
        rows.append(dict(group="linear-a:T5", split="validation", ordered=True, sequences=[["AB2", "AB1"]]))
        docs = {r["group"]: [dict(site="West" if r["split"] == "train" else "East")] for r in rows}
        docs["linear-a:T0"].append(dict(site="Elsewhere"))
        graph = leads._graph(rows, draws=99)
        frozen = graph["shortlist_sha256"]
        leads._context(graph, docs, rows)
        self.assertEqual(frozen, graph["shortlist_sha256"])
        self.assertEqual(graph["nodes"][0]["sites"], {"West": "3 of 3", "East": "0 of 1", "Unknown": "1 of 1"})
        self.assertEqual(len([e for e in graph["edges"] if e["relation"] == "catalogued_site"]), 3)
