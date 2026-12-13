import json
import unittest
from pathlib import Path
from types import SimpleNamespace
import tempfile

import torch
from pictoglyphml.experiments import pg_mmm_final as f
from pictoglyphml.experiments import pg_augmentation_training as t
from pictoglyphml.experiments import pg_image_augmentation as a
from pictoglyphml.experiments import pg_research_common as c
from pictoglyphml.experiments import pg_symbol_sets as h
from pictoglyphml.experiments.tests.test_pg_image_augmentation import fixture, fake_encoder


class FinalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
        cls.tmp=tempfile.TemporaryDirectory();cls.addClassCleanup(cls.tmp.cleanup);cls.root=Path(cls.tmp.name)
        cls.cache,cls.images,cls.rows=fixture(cls.root)
        data=c.load(SimpleNamespace(cache=cls.cache,dataset=None,device='cpu'))
        aug=cls.root/'augmentation';aug.mkdir();c.write_json(aug/'configuration.json',{'original_matrix_sha256':a.matrix_hash(data.x),'metadata_matrix_sha256':a.matrix_hash(data.m)})
        a.build_views(data,a.SourceLocator(cls.images),fake_encoder,aug,batch_size=7,previews=0)
        hierarchy=cls.root/'hierarchy';hierarchy.mkdir();c.write_json(hierarchy/'hierarchy_configuration.json',{'input_matrix_sha256':{'visual_float32':a.matrix_hash(data.x),'metadata_float32':a.matrix_hash(data.m)}})
        with (hierarchy/'occurrence_index.jsonl').open('w') as stream:
            for i,row in enumerate(data.rows):stream.write(json.dumps(dict(row,row=i,symbol=data.labels[i]))+'\n')
        seed=hierarchy/'seed-17';seed.mkdir();c.write_json(seed/'support_membership.json',t.support_membership(data,h.nested_supports(h.all_reference_groups(data),17)))
        cls.training=cls.root/'training';args=SimpleNamespace(hierarchy=hierarchy,output=cls.training,epochs=1,batch_size=3,embedding_dimension=8,lr=.001,metadata_dropout=.15,consistency_weight=.5,seeds=[17],support_counts=[1,3]);t.run(data,t.CachedViews(data,aug),args)
        cls.frozen=cls.root/'freeze.json';f.freeze(cls.cache,cls.training,cls.frozen,'cpu',[17],3)

    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_frozen_evaluation_uses_reserved_queries(self):
        result=f.evaluate(self.cache,self.training,self.frozen,self.root/'evaluation',self.images,'cpu',2,fake_encoder)
        self.assertEqual(result['reserved_queries'],2);self.assertEqual(set(result['mean_across_seeds']),{'visual','fused'});self.assertTrue((self.root/'evaluation'/'metrics.csv').is_file())

    def test_changed_freeze_rejected(self):
        spec=json.loads(self.frozen.read_text());spec['support']=1;path=self.root/'tampered.json';c.write_json(path,spec)
        with self.assertRaisesRegex(ValueError,'Frozen protocol'):
            f.evaluate(self.cache,self.training,path,self.root/'bad',self.images,'cpu',2,fake_encoder)
        self.assertFalse((self.root/'bad').exists())

    def test_encoder_mismatch_before_test(self):
        with self.assertRaisesRegex(ValueError,'does not reproduce'):
            f.evaluate(self.cache,self.training,self.frozen,self.root/'badencoder',self.images,'cpu',2,lambda images:-fake_encoder(images))
        self.assertFalse((self.root/'badencoder').exists())

    def test_locator_partition_guard(self):
        with self.assertRaisesRegex(ValueError,'query partition'):f.QueryLocator(self.images).locate(self.rows[0])


if __name__=='__main__':unittest.main()
