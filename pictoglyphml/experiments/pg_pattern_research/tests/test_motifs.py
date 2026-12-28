from collections import Counter
from copy import deepcopy
import unittest

import numpy as np

from pictoglyphml.experiments.pg_pattern_research import motifs


def row(group, *runs, side="train"):
    return dict(group=group, split=side, ordered=True, sequences=[list(run) for run in runs])


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row("a","AAAB","ABCA"), row("b","ABCAAB"), row("c","BBCAB","BC")]

    def test_exhaustive_against_unencoded_shared_shuffle(self):
        rng = np.random.default_rng(91001)
        counts = [Counter() for i in range(22)]
        for r in self.rows:
            objects = [set() for _ in counts]
            for run in r["sequences"]:
                shuffled = [run,*rng.permuted(np.tile(run,(21,1)),axis=1)]
                for i,tokens in enumerate(shuffled):
                    for w in (2,3,4,5):
                        objects[i].update(tuple(tokens[j:j+w]) for j in range(len(tokens)-w+1))
            for c, words in zip(counts,objects):
                c.update(words)
        allkeys = set().union(*counts)
        totals = {k:sum(c[k] for c in counts) for k in allkeys}
        maxima = [max(22*c[k]-totals[k] for k in allkeys) for c in counts[1:]]
        scores, _ = motifs.scan(self.rows,device="cpu",draws=21)
        self.assertEqual({tuple(s["signs"]) for s in scores},set(counts[0]))
        for item in scores:
            k = tuple(item["signs"])
            self.assertEqual(item["hits"],counts[0][k])
            self.assertEqual(item["expected"],(totals[k]-counts[0][k])/21)
            self.assertEqual(item["p_max"],(1+sum(x>=22*counts[0][k]-totals[k] for x in maxima))/22)

    def test_one_parent_one_vote_and_no_bridge(self):
        held = [row("a","ABAB","C","D",side="validation"),row("b","ACBD",side="validation")]
        patterns = [dict(signs=list(s)) for s in ("BC","AB","ABAB","CD","ABA","AAB","ZZ")]
        scores, union = motifs.scan(held,patterns=patterns,draws=12,device="cpu")
        self.assertEqual([r["hits"] for r in scores],[0,1,1,0,1,0,0])
        self.assertEqual(union[0],1)
        self.assertTrue(all(r["parents"] in ([],["a"]) for r in scores))
        with self.assertRaisesRegex(ValueError,"Duplicate motif"):
            motifs.replay(held,patterns+patterns[:1])

    def test_unseen_signs_do_not_form_false_matches(self):
        trial = [dict(signs=list("ABC"))]
        for text in ("A?C","XYZ","ABCDE","CBA"):
            score = motifs.replay([row("a",text,side="validation")],trial,draws=15)[0]
            self.assertEqual(score["hits"],int("ABC" in text))
        no_pairs = [row("a","X","Z",side="validation")]
        self.assertEqual(motifs.replay(no_pairs,trial,draws=15)[0]["p_max"],1)

    def test_no_rank_change_on_relabelling_and_reordering(self):
        rows = deepcopy(self.rows)
        mapping = {"A":"x7","B":"x77","C":"x1"}
        for r in rows:
            r.update(meta={"label":"changed"}, sequences=[[mapping[t] for t in s] for s in r["sequences"]])
        a = motifs.freeze(self.rows,"full",draws=99)
        b = motifs.freeze(rows[::-1],"full",draws=99)
        self.assertTrue(a["patterns"])
        for p in a["patterns"]:
            p["signs"] = [mapping[t] for t in p["signs"]]
        self.assertEqual(a,b)

    def test_split_and_parent_identity(self):
        for bad in [dict(self.rows[0],split="test"),dict(self.rows[0],ordered=False),
                    dict(self.rows[0],sequences=[[]]),self.rows[-1]]:
            with self.assertRaises(ValueError):
                motifs.freeze([bad,self.rows[-1]],"full",draws=9)
        with self.assertRaises(ValueError):
            motifs.replay(self.rows,[])
