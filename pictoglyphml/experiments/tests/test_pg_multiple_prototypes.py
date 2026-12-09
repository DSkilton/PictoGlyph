import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from pictoglyphml.experiments import pg_multiple_prototypes as p
from pictoglyphml.experiments import pg_augmentation_training as t
from pictoglyphml.experiments import pg_image_augmentation as a
from pictoglyphml.experiments import pg_research_common as c
from pictoglyphml.experiments import pg_symbol_sets as h
from pictoglyphml.experiments.tests.test_pg_image_augmentation import fixture, fake_encoder


class PrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads(); torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory(); cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cache, images, _ = fixture(cls.root)
        cls.data = c.load(SimpleNamespace(cache=cache, dataset=None, device='cpu'))
        aug = cls.root/'augmentation'; aug.mkdir()
        c.write_json(aug/'configuration.json', {'original_matrix_sha256': a.matrix_hash(cls.data.x), 'metadata_matrix_sha256': a.matrix_hash(cls.data.m)})
        a.build_views(cls.data, a.SourceLocator(images), fake_encoder, aug, batch_size=7, previews=0)
        hierarchy = cls.root/'hierarchy'; hierarchy.mkdir()
        c.write_json(hierarchy/'hierarchy_configuration.json', {'input_matrix_sha256': {'visual_float32': a.matrix_hash(cls.data.x), 'metadata_float32': a.matrix_hash(cls.data.m)}})
        with (hierarchy/'occurrence_index.jsonl').open('w') as f:
            for i, row in enumerate(cls.data.rows): f.write(json.dumps(dict(row,row=i,symbol=cls.data.labels[i]))+'\n')
        seed = hierarchy/'seed-17'; seed.mkdir()
        cls.supports = h.nested_supports(h.all_reference_groups(cls.data),17)
        c.write_json(seed/'support_membership.json', t.support_membership(cls.data,cls.supports))
        cls.training = cls.root/'training'
        args = SimpleNamespace(hierarchy=hierarchy, output=cls.training, epochs=2, batch_size=3, embedding_dimension=8, lr=.001, metadata_dropout=.15, consistency_weight=.5, seeds=[17], support_counts=[1,3])
        t.run(cls.data,t.CachedViews(cls.data,aug),args)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_clusters_are_deterministic_and_nonempty(self):
        vectors=np.array([[1,0],[.99,.01],[0,1],[.01,.99]])
        self.assertEqual(p.cluster_groups([1,2,3,4],vectors,2),[[1,2],[3,4]])
        self.assertEqual(p.cluster_groups([1,2,3,4],np.ones((4,2)),2),[[1,2,3],[4]])

    def test_same_members_and_budget(self):
        matrix=self.data.x.numpy()
        groups=p.assignments(self.data,self.supports,3,matrix,matrix,17)
        self.assertEqual(groups,p.assignments(self.data,self.supports,3,matrix,matrix,17))
        for method in p.METHODS:
            self.assertEqual(sorted(i for _,_,rows in groups[method] for i in rows),list(range(self.data.n)))
            if method!='single': self.assertEqual(len(groups[method]),len(groups['style']))
        self.assertEqual([len(rows) for _,_,rows in groups['style']],[len(rows) for _,_,rows in groups['shuffled_style']])

    def test_missing_style_is_separate_and_validation_is_rejected(self):
        ids=self.supports[0]; row=self.data.rows[ids[0]]; old=row['style']
        try:
            row['style']='UNC'; self.assertIn(None,[style for style,_ in p.style_groups(self.data,ids)])
        finally: row['style']=old
        with self.assertRaisesRegex(ValueError,'Non-reference'): p.style_groups(self.data,[self.data.n])

    def test_class_max_not_prototype_ranking(self):
        groups=[(0,None,[self.supports[0][0]]),(0,None,[self.supports[0][1]]),(1,None,[self.supports[1][0]])]
        scores,proto=p.score_groups(self.data,self.data.x,groups)
        direct=self.data.x[self.data.n:]@proto.T
        torch.testing.assert_close(scores[:,0],direct[:,:2].max(1).values)
        torch.testing.assert_close(scores[:,1],direct[:,2])

    def test_saved_index_mismatch_rejected(self):
        path=self.training/'occurrence_index.jsonl'; original=path.read_text()
        rows=t.jsonl(path); rows[0]['source_record']['style']='fake'
        try:
            path.write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
            with self.assertRaisesRegex(ValueError,'identity or metadata'): p.verify_inputs(self.data,self.training,[17],[1,3])
        finally: path.write_text(original)

    def test_full_run_reproduces_baseline_and_saves_membership(self):
        out=self.root/'prototypes'; result=p.run(self.data,SimpleNamespace(training=self.training,output=out,seeds=[17],support_counts=[1,3]))
        self.assertEqual(len(result),20)
        self.assertTrue(json.loads((out/'summary.json').read_text())['baseline_reproduced'])
        with (out/'summary.csv').open() as f: rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),120)
        for row in rows:
            if row['support']=='1': self.assertAlmostEqual(float(row['mrr_delta_vs_single']),0)
        for path in out.rglob('prototype_membership.jsonl'):
            members=[member for group in t.jsonl(path) for member in group['members']]
            self.assertTrue(all(member['row']<self.data.n for member in members))
            self.assertEqual(len(members),len({m['row'] for m in members}))


if __name__=='__main__': unittest.main()
