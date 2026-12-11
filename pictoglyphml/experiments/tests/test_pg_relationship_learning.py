import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from pictoglyphml.experiments import pg_relationship_learning as r
from pictoglyphml.experiments import pg_augmentation_training as t
from pictoglyphml.experiments import pg_research_common as c
from pictoglyphml.experiments import pg_symbol_sets as h
from pictoglyphml.experiments import pg_image_augmentation as a
from pictoglyphml.experiments.tests.test_pg_image_augmentation import fixture, fake_encoder


class RelationshipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads(); torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_contrastive_cross_document_only(self):
        z=torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]],requires_grad=True)
        y=torch.tensor([0,0,1,1]); docs=torch.tensor([0,1,0,1])
        loss,count=r.contrastive(z,y,docs); self.assertEqual(count,4); self.assertLess(float(loss.detach()),.001)
        loss.backward(); self.assertTrue(torch.isfinite(z.grad).all())
        loss,count=r.contrastive(z,y,y); self.assertEqual(count,0); self.assertEqual(float(loss.detach()),0)
        worse,_=r.contrastive(z[[0,2,1,3]],y,docs); self.assertGreater(float(worse.detach()),1)

    def test_shuffle_preserves_missing_counts_and_validation(self):
        y=torch.tensor([0,0,1,1,2,2,-1,0,1,-1]); n=7
        shuffled=r.shuffled_targets(y,n,17)
        self.assertEqual(sorted(y[:n].tolist()),sorted(shuffled[:n].tolist()))
        torch.testing.assert_close(shuffled[n:],y[n:]); torch.testing.assert_close(shuffled<0,y<0)
        torch.testing.assert_close(shuffled,r.shuffled_targets(y,n,17))
        self.assertTrue((shuffled[:n]!=y[:n]).any())

    def test_geometry_and_probe(self):
        z=torch.tensor([[1.,0.],[0.,1.],[1.,0.],[0.,1.]])
        y=torch.tensor([0,1,0,1]); report=r.geometry(z,y,2)
        self.assertAlmostEqual(report['same_distance'],0); self.assertAlmostEqual(report['different_distance'],1)
        self.assertEqual(report['supported_queries'],2); self.assertEqual(r.style_probe(z,y,2,2)['accuracy'],1)
        self.assertIsNone(r.geometry(z,torch.full((4,),-1),2))

    def test_relationship_head_does_not_receive_metadata(self):
        data=SimpleNamespace(x=torch.zeros(2,4),m=torch.eye(2),classes=['a','b'])
        model=r.RelationshipModel(data,8,True,True).eval(); x=torch.randn(2,4)
        with torch.no_grad():
            left=model(x,data.m,torch.ones(2,dtype=torch.bool)); right=model(x,data.m.flip(0),torch.ones(2,dtype=torch.bool))
        torch.testing.assert_close(left['style_logits'],right['style_logits']); torch.testing.assert_close(left['style'],right['style'])

    def test_end_to_end_with_existing_baselines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); cache,images,_=fixture(root); data=c.load(SimpleNamespace(cache=cache,dataset=None,device='cpu'))
            augmentation=root/'augmentation'; augmentation.mkdir()
            c.write_json(augmentation/'configuration.json',{'original_matrix_sha256':a.matrix_hash(data.x),'metadata_matrix_sha256':a.matrix_hash(data.m)})
            a.build_views(data,a.SourceLocator(images),fake_encoder,augmentation,batch_size=7,previews=0)
            hierarchy=root/'hierarchy'; hierarchy.mkdir()
            c.write_json(hierarchy/'hierarchy_configuration.json',{'input_matrix_sha256':{'visual_float32':a.matrix_hash(data.x),'metadata_float32':a.matrix_hash(data.m)}})
            with (hierarchy/'occurrence_index.jsonl').open('w') as f:
                for i,row in enumerate(data.rows): f.write(json.dumps(dict(row,row=i,symbol=data.labels[i]))+'\n')
            seed=hierarchy/'seed-17'; seed.mkdir(); c.write_json(seed/'support_membership.json',t.support_membership(data,h.nested_supports(h.all_reference_groups(data),17)))
            training=root/'training'; args=SimpleNamespace(hierarchy=hierarchy,output=training,epochs=1,batch_size=6,embedding_dimension=8,lr=.001,metadata_dropout=.15,consistency_weight=.5,seeds=[17],support_counts=[3])
            t.run(data,t.CachedViews(data,augmentation),args)
            baseline_hash=c.sha(training/'summary.json'); db_hash=c.sha(cache/'embeddings.sqlite3')
            args=SimpleNamespace(cache=cache,augmentation=augmentation,training=training,output=root/'result',device='cpu',seeds=[17],epochs=2,batch_size=6,dimension=8,support=3,lr=.001,contrast_weight=.25,relationship_weight=.5,plot_limit=10,no_plots=True)
            result=r.run(args); self.assertEqual(len(result['per_seed']),8); self.assertFalse(result['training_approved'])
            for arm in r.ARMS:
                folder=args.output/'seed-17'/arm
                with np.load(folder/'embeddings.npz',allow_pickle=False) as f:
                    self.assertEqual(f['combined'].shape,(len(data.rows),8)); self.assertTrue(np.isfinite(f['combined']).all()); self.assertEqual(len(f['prototypes']),len(data.classes))
                self.assertEqual(json.loads((folder/'training.json').read_text())['parent_draws'],data.n*2)
            self.assertEqual(c.sha(training/'summary.json'),baseline_hash); self.assertEqual(c.sha(cache/'embeddings.sqlite3'),db_hash)
            self.assertTrue((args.output/'summary.csv').exists()); self.assertTrue((args.output/'paired_comparisons.csv').exists()); self.assertTrue((args.output/'seed-17/shuffled_relationship/reference_style_targets.npy').exists()); self.assertTrue(all(json.loads(line)['source_record']['partition']!='test' for line in (args.output/'occurrence_index.jsonl').read_text().splitlines())); self.assertIn('metadata_intervention.recorded_minus_wrong_mrr',result['aggregate']['relationship']); self.assertEqual(result['aggregate']['relationship']['relationship_prediction.accuracy']['sd'],None)

    def test_projection_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp); rng=np.random.default_rng(17); x=rng.normal(size=(12,6)).astype(np.float32)
            data=SimpleNamespace(n=4,rows=[{'sha256':str(i),'style':['ABD','BIO'][i%2],'source_document':str(i//2)} for i in range(12)],labels=['A','B']*6)
            results=r.projections(output,{'synthetic':x},data,8,17)
            self.assertEqual(len(results),2); self.assertTrue((output/'projections'/'synthetic-pca-2d.html').exists()); self.assertTrue((output/'projections'/'synthetic-tsne-3d.html').exists()); self.assertTrue((output/'projections'/'plotly.min.js').exists())


if __name__=='__main__': unittest.main()
