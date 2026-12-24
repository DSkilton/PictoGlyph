import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from pictoglyphml.experiments.pg_contextual_research.sequence import PRIOR_WEIGHT, _fit, _windows, run


def row(group, split, *sequences, ordered=True):
    return dict(group=group, split=split, ordered=ordered, script="Greek", source="fixture",
                tokens=list("".join(sequences)), sequences=[list(s) for s in sequences],
                sequence_ids=[f"{group}-{i}" for i in range(len(sequences))])


class SequenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        self.rows = [row("a", "train", *(["αβγ"] * 8)), row("b", "train", "αβγ", "αδγ"),
                     row("v", "validation", "αβγ", "αωγ")]

    def test_evidence_and_unseen_target(self):
        result = run(self.rows, self.output, 17)
        self.assertEqual(result["P8"]["status"], "COMPLETE")
        masked = result["P8"]["missing"]
        self.assertEqual(masked["observed"]["top1"], .5)
        self.assertEqual(masked["observed"]["vocabulary_coverage"], .5)
        self.assertEqual(masked["observed"]["mrr"], .5)
        self.assertEqual(result["P10"]["coverage"], 1)
        self.assertEqual(result["P10"]["selective_top1"], .5)
        a, b = [json.loads(s) for s in (self.output / "hypotheses.jsonl").read_text().splitlines()]
        self.assertEqual(a["candidates"], b["candidates"])
        self.assertIsNone(b["rank"])
        winner = a["candidates"][0]
        self.assertEqual(winner["sign"], "β")
        self.assertEqual(winner["context_matches"], 9)
        self.assertEqual(winner["competing_matches"], 1)
        self.assertEqual(winner["counterexample"]["sign"], "δ")
        self.assertEqual(winner["counterexample"]["reference"]["sequence_id"], "b-1")
        self.assertEqual({ref["sequence_id"] for ref in winner["references"]}, {"a-0", "b-0"})
        self.assertEqual(masked["shuffle"]["n"], masked["unigram"]["n"])

    def test_no_crossing_or_future(self):
        train = [row("a", "train", "αβγ", "δε")]
        self.assertEqual([(ctx, y) for ctx, y, _ in _windows(train, "next")],
                         [(("α",), "β"), (("β",), "γ"), (("δ",), "ε")])
        self.assertEqual([(ctx, y) for ctx, y, _ in _windows(train, "missing")], [(("α", "γ"), "β")])
        self.rows[-1]["ordered"] = False
        self.assertEqual(run(self.rows, self.output, 17)["P8"]["status"], "BLOCKED_DATA")

    def test_abstain_single_supporting_group(self):
        result = run([self.rows[0], self.rows[-1]], self.output, 17)
        self.assertEqual(result["P10"]["coverage"], 0)
        self.assertIsNone(result["P10"]["selective_top1"])

    def test_abstain_exact_tie(self):
        train = [row(g, "train", "AAA", "ABA", "BB", "BB") for g in ("x", "y")]
        result = run([*train, row("z", "validation", "ABA")], self.output, 17)
        self.assertEqual(result["P10"]["answered"], 0)

    def test_witness_metadata_does_not_affect_ranking(self):
        summary = run(self.rows, self.output, 17)
        self.rows[0].update(region="example", date_min=0)
        self.rows[-1].update(region="hidden", date_min=999)
        self.assertEqual(summary, run(self.rows[::-1], self.output, 17))
        text = (self.output / "hypotheses.jsonl").read_text()
        self.assertNotIn("hidden", text)
        evidence = json.loads(text.splitlines()[0])["candidates"][0]["references"]
        self.assertEqual(evidence[0]["recorded_context"], {"region": "example", "date_min": 0})

    def test_ranks_match_dense_reference(self):
        train = [row("a", "train", "ABCDEABCAFCCAFFAABACBAABBCCDDEEA")]
        freq = Counter(train[0]["tokens"])
        predict = _fit(train, "next", "observed", freq, 17)
        for sign in [*freq, "Z"]:
            window = Counter(s for key, s, _ in _windows(train, "next") if key == (sign,))
            weights = {s: window[s] * freq.total() + PRIOR_WEIGHT * freq[s] for s in freq}
            dist = predict((sign,))
            order = sorted(freq, key=lambda s: (-weights[s], s))
            self.assertEqual([dist.rank(s) for s in order], list(range(1, len(freq) + 1)))
            self.assertEqual([c["sign"] for c in dist.candidates()], order[:3])
            self.assertAlmostEqual(dist.confidence, weights[order[0]] / sum(weights.values()))

    def test_reserved_and_repeated_groups_rejected(self):
        for extra in (row("reserved", "test", "αβγ"), row("v", "train", "δεζ")):
            with self.assertRaises(ValueError):
                run([*self.rows, extra], self.output, 17)
