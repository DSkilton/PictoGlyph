import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_sign_investigation import assets, fusion, images


def row(group, s, label):
    return dict(tokens=list(s), sequences=[list(s)], group=group, meta=dict(motif=label))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.stage = Path(context.name)
        self.addCleanup(context.cleanup)
        self.train = [row('a','ABC','I'),row('b','ABC','I'),row('<c>','ADC','II')]
        self.val = [row('<held>','ABC','I'),row('other','AEZ',None)]

    def test_explanations_tally_and_exclude_held_evidence(self):
        records = fusion.p65('indus',self.train,self.val,'cpu',self.stage,self.stage)
        self.assertEqual(len({r['eval_sha256'] for r in records}),1)
        self.assertTrue(all(r['known']==1 and r['n']==2 and not r['synthetic_crops'] for r in records))
        self.assertNotIn('shape',{r['method'] for r in records})
        review = (self.stage/'indus-review.html').read_text()
        self.assertNotIn('<held>',review)
        self.assertIn('&lt;held&gt;',review)
        cases = [json.loads(line) for line in (self.stage/'indus-evidence.jsonl').read_text().splitlines()]
        best = cases[0]['options'][0]
        self.assertEqual(best['parallels'],['a','b'])
        self.assertEqual(best['counterexamples'],['<c>'])
        self.assertEqual(cases[1]['credit'],0)
        for c in cases:
            for item in c['options']:
                self.assertAlmostEqual(sum(item['votes'].values()),item['score'])

    def test_held_answer_and_unavailable_clues_have_no_vote(self):
        def score():
            return fusion._votes(self.train,self.val,fusion._cases(self.val),fusion._training(self.train))
        signs,votes,shuffled = score()
        self.val[0]['sequences'][0][1]='D'
        self.val[0]['tokens'][1]='D'
        signs2,votes2,shuffled2 = score()
        for k in signs:
            np.testing.assert_array_equal(signs[k],signs2[k])
        np.testing.assert_array_equal(votes['motif'],votes2['motif'])
        np.testing.assert_array_equal(shuffled,shuffled2)
        self.assertFalse(votes['motif'][1].any())
        self.assertFalse(signs['right'][1].any())

    def test_top_three_ties_and_unknowns(self):
        first, third = fusion._credit(np.ones((2,4)),np.array([1,-1]))
        np.testing.assert_array_equal(first,[.25,0])
        np.testing.assert_array_equal(third,[.75,0])

    def test_typography_uses_fixed_corruption_and_abstains_on_missing_forms(self):
        glyphs = {'A':np.eye(32),'B':np.eye(32)[::-1]}
        with patch.object(images,'shapes',return_value=glyphs):
            args = ('linear-a',self.stage,[],[],['A','B'],['a','b'],['B','X'],'cpu')
            scores, present, digest = images.visual_votes(*args)
            self.assertEqual(present.tolist(),[True,False])
            self.assertEqual(digest,images.visual_votes(*args)[2])
            self.assertFalse(scores[1].any())

    def test_offline_missing_wrong_or_symlinked_asset(self):
        spec = ('https://example.invalid/glyph',4,hashlib.sha256(b'test').hexdigest())
        path = self.stage / 'glyph'
        with self.assertRaises(FileNotFoundError):
            assets.cached(self.stage,path.name,True,spec)
        path.write_bytes(b'test')
        self.assertEqual(assets.cached(self.stage,path.name,True,spec),path)
        path.write_bytes(b'edit')
        with self.assertRaises(ValueError):
            assets.cached(self.stage,path.name,False,spec)
        self.assertEqual(path.read_bytes(),b'edit')
        (self.stage/'link').symlink_to(path)
        with self.assertRaises(ValueError):
            assets.cached(self.stage,'link',True,spec)
