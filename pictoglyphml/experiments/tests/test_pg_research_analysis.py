import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from pictoglyphml.experiments import pg_research_analysis as r
from pictoglyphml.experiments import pg_occlusion_analysis as o
from pictoglyphml.experiments import pg_explainability as e
from pictoglyphml.experiments import pg_research_common as c
from pictoglyphml.experiments.tests import test_pg_multiple_prototypes as fixture
from pictoglyphml.experiments.tests.test_pg_image_augmentation import fake_encoder


class ResearchAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.PrototypeTests.setUpClass(); cls.addClassCleanup(fixture.PrototypeTests.doClassCleanups); cls.addClassCleanup(fixture.PrototypeTests.tearDownClass)
        cls.data=fixture.PrototypeTests.data; cls.root=fixture.PrototypeTests.root; cls.training=fixture.PrototypeTests.training
        cls.explain=cls.root/'explanations_for_analysis'; e.run(cls.data,SimpleNamespace(training=cls.training,augmentation=cls.root/'augmentation',output=cls.explain,seeds=[17],support=3,background=4,background_seed=2026,batch_size=3,galleries=['original_gallery','pooled_gallery']))

    def test_group_bootstrap(self):
        actual=r.bootstrap([0,0,0,1],['a','a','a','b'],2000,17)
        self.assertAlmostEqual(actual['delta'],.25);self.assertEqual(actual['components'],2);self.assertEqual(actual['ci_low'],0);self.assertEqual(actual['ci_high'],1)
        self.assertIsNone(r.bootstrap([1,2],['a','a'],20,17)['ci_low'])
        self.assertEqual(actual,r.bootstrap([0,0,0,1],['a','a','a','b'],2000,17))

    def test_cka_invariance_and_constant(self):
        x=np.array([[1.,2.],[3.,4.],[8.,1.]])
        self.assertAlmostEqual(r.linear_cka(x,3*x[:,::-1]+8),1)
        self.assertIsNone(r.linear_cka(x,np.ones_like(x)))
        with self.assertRaises(ValueError):r.linear_cka(x,x[:2])

    def test_duplicate_query_rows_rejected(self):
        src=self.explain/'seed-17'/'original_gallery'/'query_interventions.csv';rows=c.read_csv(src);out=self.root/'bad_ranks.csv'
        e.write_csv(out,rows+[rows[0]])
        with self.assertRaisesRegex(ValueError,'duplicate query row'):r.read_rank_file(self.data,out)

    def test_risk_ties_not_split(self):
        rows=r.risk_coverage([1,2,1],[.9,.9,.1]);self.assertEqual(len(rows),2);self.assertEqual(rows[0]['accepted'],2);self.assertEqual(rows[0]['risk'],.5);self.assertAlmostEqual(rows[-1]['risk'],1/3)

    def test_geometry_and_partition_safety(self):
        rows,near=r.geometry(self.data,self.data.x.numpy());self.assertEqual(len(rows),2);self.assertTrue(all(x['reference_row']<self.data.n for x in near));self.assertTrue(all(0<=x['knn_purity']<=1 for x in rows))

    def test_full_research_analysis(self):
        out=self.root/'research_audit'; args=SimpleNamespace(training=self.training,explainability=self.explain,augmentation=self.root/'augmentation',output=out,seeds=[17],galleries=['original_gallery','pooled_gallery'],support=3,bootstrap=50,background=3,background_repeats=2,analysis_seed=2026,batch_size=3,image_root=self.root/'images',image_limit=0)
        r.run(self.data,args)
        cfg=json.loads((out/'configuration.json').read_text());self.assertEqual(cfg['status'],'DEVELOPMENT_VALIDATION_ONLY');self.assertEqual(cfg['audit']['images_checked'],len(self.data.rows))
        self.assertTrue(all(int(x['row'])>=self.data.n for x in c.read_csv(out/'shap_stability.csv')))
        self.assertTrue(all(int(x['row'])<len(self.data.rows) for x in c.read_csv(out/'image_quality.csv')))
        self.assertTrue(all(x['ci_low']=='' for x in c.read_csv(out/'paired_bootstrap.csv')))
        self.assertTrue((out/'plotly.min.js').is_file());self.assertIn('linear CKA',(out/'index.html').read_text())
        self.assertTrue(all(int(x)<self.data.n for row in json.loads((out/'backgrounds.json').read_text()) for x in row['rows']))

    def test_mask_windows_and_source_unchanged(self):
        image=Image.new('RGB',(3,5),'white');before=image.tobytes();boxes=o.windows(3,5,6);self.assertEqual(len(boxes),15)
        self.assertEqual(sum((x1-x0)*(y1-y0) for x0,y0,x1,y1 in boxes),15)
        self.assertEqual(len(list(o.masked_images(image,boxes,'neutral_gray'))),15);self.assertEqual(image.tobytes(),before)

    def test_occlusion_full_run_mock_encoder(self):
        out=self.root/'occlusion';args=SimpleNamespace(training=self.training,output=out,seed=17,support=3,image_root=self.root/'images',selection_seed=2026,limit=2,grid=3,batch_size=4,random_control=True)
        summary=o.run(self.data,args,encoder=fake_encoder);self.assertEqual(len(summary),2)
        rows=c.read_csv(out/'occlusion_patches.csv');self.assertEqual(len(rows),36);self.assertTrue(all(int(x['row'])>=self.data.n for x in rows));self.assertTrue(all(x['random_head_margin_drop']!='' for x in rows));self.assertTrue((out/'index.html').is_file())
        for row in rows:self.assertAlmostEqual(float(row['unmasked_margin'])-float(row['masked_margin']),float(row['margin_drop']),places=6)

    def test_occlusion_rank_mismatch_excluded_only_with_opt_in(self):
        original=o.rank_for
        for skip in (False,True):
            with self.subTest(skip=skip):
                out=self.root/f'occlusion_mismatch_{skip}';args=SimpleNamespace(training=self.training,output=out,seed=17,support=3,image_root=self.root/'images',selection_seed=2026,limit=2,grid=3,batch_size=4,random_control=False,skip_unreproduced=skip)
                calls=0
                def rank(scores,target):
                    nonlocal calls
                    calls+=1
                    return original(scores,target)+1 if calls==1 else original(scores,target)
                with patch.object(o,'rank_for',side_effect=rank):
                    if skip:
                        result=o.run(self.data,args,encoder=fake_encoder);self.assertEqual(len(result),1)
                        cfg=json.loads((out/'configuration.json').read_text());self.assertFalse(cfg['selection_complete']);self.assertEqual(len(cfg['selected']),2)
                        patches=c.read_csv(out/'occlusion_patches.csv');self.assertEqual(len(patches),18)
                    else:
                        with self.assertRaisesRegex(ValueError,'RANK_MISMATCH'):o.run(self.data,args,encoder=fake_encoder)
                audit=c.read_csv(out/'baseline_verification.csv');self.assertEqual(audit[0]['status'],'RANK_MISMATCH');self.assertLessEqual(float(audit[0]['max_score_error']),.005)
                self.assertEqual(len(c.read_csv(out/'image_failures.csv')),1)
                if skip:self.assertEqual(audit[1]['status'],'VERIFIED');self.assertNotEqual(audit[0]['row'],patches[0]['row'])

    def test_occlusion_rejects_wrong_image_encoder(self):
        args=SimpleNamespace(training=self.training,output=self.root/'bad_occlusion',seed=17,support=3,image_root=self.root/'images',selection_seed=2026,limit=1,grid=3,batch_size=4,random_control=False)
        with self.assertRaisesRegex(ValueError,'cache cosine mismatch'):o.run(self.data,args,encoder=lambda images:np.tile([0,1,0,0,0,0],(len(images),1)))


if __name__=='__main__':unittest.main()
