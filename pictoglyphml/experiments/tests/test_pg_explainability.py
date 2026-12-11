import csv
import json
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from pictoglyphml.experiments import pg_explainability as e
from pictoglyphml.experiments.tests import test_pg_multiple_prototypes as fixture


class ExplainabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.PrototypeTests.setUpClass()
        cls.addClassCleanup(fixture.PrototypeTests.doClassCleanups)
        cls.addClassCleanup(fixture.PrototypeTests.tearDownClass)
        cls.data=fixture.PrototypeTests.data
        cls.root=fixture.PrototypeTests.root
        cls.training=fixture.PrototypeTests.training

    def test_two_group_shapley(self):
        a,b=e.shapley_two(torch.tensor(1.),torch.tensor(3.),torch.tensor(2.),torch.tensor(6.))
        self.assertAlmostEqual(float(a),3.)
        self.assertAlmostEqual(float(b),2.)
        self.assertAlmostEqual(float(a+b),5.)

    def test_conservative_rank_and_fixed_rival(self):
        s=torch.tensor([[.5,.5,.4],[.2,.4,.5],[.1,.2,.3]])
        y=torch.tensor([0,2,-1])
        self.assertEqual(e.ranks(s,y).tolist(),[2,1,0])
        self.assertEqual(e.fixed_rivals(s,y)[:2].tolist(),[1,1])

    def test_leave_one_out(self):
        q=torch.tensor([1.,0.]); members=torch.tensor([[1.,0.],[0.,1.]])
        values=e.leave_one_out(q,members)
        self.assertAlmostEqual(values[0],2**-.5,places=6)
        self.assertAlmostEqual(values[1],2**-.5-1,places=6)
        self.assertIsNone(e.leave_one_out(q,members[:1]))
        self.assertEqual(e.leave_one_out(q,torch.tensor([[1.,0.],[-1.,0.],[1.,0.]]))[0],None)

    def test_metadata_removed_falls_back_to_visual(self):
        d=self.data; model=e.load_model(d,self.training/'seed-17'/'fused_consistency'/'model.pt')
        actual=e.encode(model,d.x,torch.zeros_like(d.m),3)
        expected=torch.nn.functional.normalize(model.visual(d.x),dim=1)
        torch.testing.assert_close(actual,expected)

    def test_full_run_both_galleries_and_additivity(self):
        out=self.root/'explainability'
        args=SimpleNamespace(training=self.training,augmentation=self.root/'augmentation',output=out,seeds=[17],support=3,background=4,background_seed=2026,batch_size=3,galleries=['original_gallery','pooled_gallery'])
        e.run(self.data,args)
        config=json.loads((out/'configuration.json').read_text())
        self.assertEqual(len(config['baseline_checks']),2)
        self.assertTrue(all(r['both_baselines_reproduced'] for r in config['baseline_checks']))
        self.assertTrue(all(i<self.data.n for i in config['background_rows']))
        for gallery in args.galleries:
            folder=out/'seed-17'/gallery
            with (folder/'modality_shap.csv').open() as f: rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),2)
            self.assertTrue((folder/'index.html').is_file())
            self.assertIn('Modality contributions',(folder/'index.html').read_text())
            self.assertTrue(all(int(r['row'])>=self.data.n for r in rows))
            for row in rows:
                self.assertAlmostEqual(float(row['image_shap'])+float(row['metadata_shap']),float(row['full_margin'])-float(row['background_margin']),places=6)
            with np.load(folder/'latent_contributions.npz') as z:
                np.testing.assert_allclose(z['contributions'].sum(1),[float(r['full_margin'])-float(r['background_margin']) for r in rows],atol=2e-6)
            with (folder/'reference_leave_one_out.csv').open() as f: loo=list(csv.DictReader(f))
            self.assertTrue(all(int(r['reference_row'])<self.data.n for r in loo))
            with (folder/'query_interventions.csv').open() as f: interventions=list(csv.DictReader(f))
            self.assertTrue(any(r['intervention']=='both_metadata_removed' for r in interventions))
        with (out/'frequency_summary.csv').open() as f: summaries=list(csv.DictReader(f))
        self.assertTrue(any(r['intervention']=='fused_full' and r['bucket']=='all' for r in summaries))


if __name__=='__main__': unittest.main()
