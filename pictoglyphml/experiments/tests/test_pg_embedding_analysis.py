import csv
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from pictoglyphml.experiments import pg_embedding_analysis as e
from pictoglyphml.experiments.tests import test_pg_multiple_prototypes as fixture


class EmbeddingAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.PrototypeTests.setUpClass()
        cls.addClassCleanup(fixture.PrototypeTests.doClassCleanups)
        cls.addClassCleanup(fixture.PrototypeTests.tearDownClass)
        cls.data = fixture.PrototypeTests.data
        cls.root = fixture.PrototypeTests.root
        cls.training = fixture.PrototypeTests.training

    def test_sample_includes_validation_and_each_reference_class(self):
        ids = e.choose_sample(self.data, 4, 17)
        self.assertEqual(len(ids),4)
        self.assertEqual(set(ids),set(e.choose_sample(self.data,4,17)))
        self.assertTrue(set(range(self.data.n,len(self.data.rows))) <= set(ids))
        self.assertEqual(set(self.data.y[ids[:2]].tolist()),{0,1})
        with self.assertRaises(ValueError): e.choose_sample(self.data,3,17)

    def test_neighbours_reference_only_self_excluded_missing_and_ties(self):
        x=np.array([[1,0],[1,0],[0,1],[1,0],[0,0]],np.float32)
        r=e.neighbours(x,[0,3,4],3)
        self.assertEqual(r['0']['items'][0][0],1)
        self.assertEqual(r['3']['best_ties'],2)
        self.assertTrue(all(j<3 for j,_ in r['3']['items']))
        self.assertEqual(r['4']['items'],[])
        self.assertIn('reason',r['4'])

    def test_conservative_rank_and_unsupported(self):
        data=SimpleNamespace(n=2,y=torch.tensor([0,1,0,-1]),classes=['a','b'])
        rows=e.retrieval_rows(data,torch.tensor([[.5,.5],[.2,.9]]))
        self.assertEqual(rows[0]['rank'],2)
        self.assertEqual(rows[0]['best_ties'],2)
        self.assertEqual(rows[1]['rank'],0)
        self.assertIsNone(rows[1]['true_score'])

    def test_projection_metadata_discrete_and_degenerate(self):
        spaces={'metadata':np.array([[1,0],[0,1],[1,0],[0,0]],np.float32)}
        maps,skipped=e.make_projections(spaces,[0,1,2,3],['pca','tsne'],17)
        self.assertEqual(maps,{})
        self.assertEqual(len(skipped),4)

    def test_preview_partition_and_checksum_guard(self):
        locator=e.PreviewLocator(self.root/'images')
        row=self.data.rows[-1]
        self.assertTrue(locator.locate_preview(row).is_file())
        with self.assertRaisesRegex(ValueError,'test'): locator.locate_preview(dict(row,partition='test'))
        with self.assertRaisesRegex(ValueError,'checksum'): locator.locate_preview(dict(row,sha256='0'*64))

    def test_end_to_end_dashboard_and_baseline_reproduction(self):
        out=self.root/'analysis'
        args=SimpleNamespace(training=self.training,output=out,seed=17,support=3,limit=8,gallery='original_gallery',methods=['pca'],image_root=self.root/'images')
        payload=e.run(self.data,args)
        config=json.loads((out/'configuration.json').read_text())
        self.assertTrue(config['baseline_reproduced'])
        self.assertEqual(len(payload['rows']),8)
        self.assertEqual(config['preview_audit']['available'],8)
        self.assertTrue((out/'index.html').is_file())
        self.assertTrue((out/'plotly.min.js').is_file())
        self.assertIn('raw/pca/2D',payload['maps'])
        self.assertEqual(set(payload['retrieval']),{'visual','fused'})
        self.assertTrue(all(i<self.data.n for members in payload['members'].values() for i in members))
        with (out/'query_errors.csv').open() as f: rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),4)
        self.assertTrue(all(int(r['row'])>=self.data.n for r in rows))


if __name__=='__main__': unittest.main()
