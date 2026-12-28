from copy import deepcopy
import unittest

import numpy as np
import torch

from pictoglyphml.experiments.pg_graph_research import discovery as d


def parent(i, text, side="train", site="north", period="lm ia"):
    seq = [list(s) for s in text.split()]
    return dict(group=f"{side}-{i}", split=side, site=site, period=period, object_type="tablet",
                sequences=seq, tokens=[t for run in seq for t in run])


def example():
    train = [parent(i, f"ABC{i}") for i in range(16)]
    held = [parent(i, f"ABC{i}", "validation", site="south") for i in range(10)]
    return train, held


class DiscoveryTests(unittest.TestCase):
    def test_exchanges_keep_object_and_context_sign_totals(self):
        rows = [parent(1, "AAB"), parent(2, "BCD"), parent(3, "X", site="east"), parent(4, "Y", period=None)]
        x = d._trades(rows, list("ABCDXY"), 29, np.random.default_rng(7))
        self.assertTrue((x.sum(1) == x[0].sum(0)).all())
        self.assertTrue((x.sum(2) == x[0].sum(1)).all())
        self.assertTrue((x[:, 2:] == x[0, 2:]).all())
        self.assertTrue((x[:, :2, 1]).all())
        self.assertTrue((x[1:] != x[0]).any())

    def test_boundaries_distances_single_votes_and_coverage(self):
        rows = [parent(1, "ABAB C", "validation"), parent(2, "AZB", "validation")]
        keys = [dict(kind="ordered", signs=list(s), distance=n) for s, n in (("AB", 1), ("BC", 1), ("AB", 2), ("AA", 2))]
        items, _, union = d._scan(rows, "ordered", "cpu", 19, keys)
        self.assertEqual([p["validation"] for p in items], [1, 0, 1, 1])
        self.assertEqual(union[0].tolist(), [True, True])
        items, _, union = d._scan(rows, "pair", "cpu", 19, [dict(kind="pair", signs=list("BC"))])
        self.assertEqual(items[0]["validation_parents"], ["validation-1"])
        self.assertEqual(union[0].tolist(), [True, False])
        self.assertTrue(all(p["validation_expected"] <= 2 for p in items))

    def test_search_max_includes_unnominated_columns_and_ties(self):
        keys = [dict(kind="pair", signs=list("AB")) for _ in range(10)]
        rows = [parent(1, "AB"), parent(2, "AB")]
        counts = torch.tensor([[2]*9+[0], [0]*9+[2], [0]*10, [0]*10], dtype=torch.int32)
        items = d._score(rows, keys, counts, True, 1)
        self.assertEqual(len(items), 9)
        self.assertTrue(all(p["rank"] == 1 and p["p_max"] == .5 for p in items))
        self.assertEqual(d._score(rows, keys, counts, True, 2)[0]["p_max"], 1.)

    def test_validation_cannot_change_selection(self):
        train, held = example()
        first = d.freeze(train, draws=39)
        original = deepcopy(first)
        self.assertTrue(first["patterns"])
        a = d.evaluate(held, first, draws=39)
        b = d.evaluate([parent(i, "Z", "validation") for i in range(10)], first, draws=39)
        self.assertEqual(first, original)
        self.assertEqual(a["coverage"]["ordered"]["hit_parents"], 10)
        self.assertEqual(b["coverage"]["ordered"]["hit_parents"], 0)
        self.assertTrue(all(p["validation_p_max"] == 1 for p in b["patterns"]))
        for side in a, b:
            self.assertEqual([{k: p[k] for k in q} for p, q in zip(side["patterns"], first["patterns"], strict=True)], first["patterns"])
        with self.assertRaises(ValueError):
            d.freeze(train + held, draws=19)
        with self.assertRaises(ValueError):
            d._study("P107", train, [dict(held[0], group=train[0]["group"])], "cpu", 19)

    def test_sites_keep_other_occurrences_and_control_period(self):
        rows = [parent(i, "A" if i < 10 else "B", site="north" if i < 10 else "south") for i in range(20)]
        held = [dict(r, split="validation", group="v"+r["group"]) for r in rows]
        result, _ = d._study("P109", rows, held, "cpu", 39)
        self.assertEqual(len(result["patterns"]), 2)
        self.assertEqual(result["coverage"]["site"]["hit_parents"], 20)
        self.assertTrue(all(p["recurring_sites"] == [p["site"]] for p in result["patterns"]))
        confounded = [dict(r, period="lm ib") if r["site"] == "south" else r for r in rows]
        self.assertEqual(d.freeze(confounded, draws=39, kinds=("site",))["patterns"], [])

    def test_order_opportunities_require_an_intact_run(self):
        rows = [parent(1, "A B"), parent(2, "AB"), parent(3, "BXA"), parent(4, "AAA")]
        key = dict(kind="ordered", signs=["A","B"], distance=1)
        self.assertEqual(d.opportunities(rows, key), 2)
        self.assertEqual(d.opportunities(rows, dict(key, distance=2)), 1)
        self.assertEqual(d.opportunities(rows, dict(key, signs=["A","A"])), 1)

    def test_period_requires_same_site_support_precision_and_enough_validation(self):
        train = [parent(i, "A" if i < 10 else "B", period="lm ia" if i < 10 else "lm ib") for i in range(20)]
        held = [dict(r, split="validation", group="v"+r["group"]) for r in train]
        result, _ = d._study("P110", train, held, "cpu", 39)
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual({p["period"] for p in result["patterns"]}, {"lm ia", "lm ib"})
        self.assertEqual(d._study("P110", train, held[:14], "cpu", 39)[0]["status"], "BLOCKED_DATA")
        for attrs in (dict(site="south"), dict(object_type="cup"), dict(period=None), dict(period="lm i"), dict(period="lh ib")):
            changed = train[:10]+[dict(r, **attrs) for r in train[10:]]
            blocked, _ = d._study("P110", changed, held, "cpu", 39)
            self.assertEqual(blocked["status"], "BLOCKED_DATA")
            self.assertFalse(blocked["training_cells"])

    def test_challenge_reports_rivals_and_keeps_the_frozen_candidates(self):
        train, held = example()
        raw, _ = d._study("P107", train, held, "cpu", 39)
        audit, _ = d._study("P113", train, held, "cpu", 39)
        self.assertEqual(audit["dominant_site"], "north")
        self.assertEqual(audit["formula_screen_n"], 0)
        self.assertEqual(audit["outside_n"], len(held))
        for pat, base in zip(audit["patterns"], raw["patterns"], strict=True):
            self.assertEqual({k: pat[k] for k in base}, base)
            self.assertTrue(pat["against_evidence"])
            self.assertFalse(pat["survives"])
            self.assertEqual(pat["challenge"]["weakest_leave_site_out"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_device_agreement(self):
        train, held = example()
        self.assertEqual(d._study("P113", train, held, "cpu", 39), d._study("P113", train, held, "cuda", 39))
