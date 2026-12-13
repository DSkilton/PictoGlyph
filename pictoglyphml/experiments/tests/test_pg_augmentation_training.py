import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from pictoglyphml.experiments import pg_augmentation_training as t
from pictoglyphml.experiments import pg_image_augmentation as a
from pictoglyphml.experiments import pg_research_common as c
from pictoglyphml.experiments import pg_symbol_sets as h
from pictoglyphml.experiments.tests.test_pg_image_augmentation import fixture, fake_encoder


class AugmentationTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads(); torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        cache, images, _ = fixture(self.root)
        self.data = c.load(SimpleNamespace(cache=cache, dataset=None, device='cpu'))
        self.augmentation = self.root / 'augmentation'; self.augmentation.mkdir()
        c.write_json(self.augmentation / 'configuration.json', {'original_matrix_sha256': a.matrix_hash(self.data.x), 'metadata_matrix_sha256': a.matrix_hash(self.data.m)})
        a.build_views(self.data, a.SourceLocator(images), fake_encoder, self.augmentation, batch_size=7, previews=0)
        self.hierarchy = self.root / 'hierarchy'; self.hierarchy.mkdir()
        c.write_json(self.hierarchy / 'hierarchy_configuration.json', {'input_matrix_sha256': {'visual_float32': a.matrix_hash(self.data.x), 'metadata_float32': a.matrix_hash(self.data.m)}})
        with (self.hierarchy / 'occurrence_index.jsonl').open('w') as f:
            for i, row in enumerate(self.data.rows): f.write(json.dumps(dict(row, row=i, symbol=self.data.labels[i]))+'\n')
        seed = self.hierarchy / 'seed-17'; seed.mkdir()
        c.write_json(seed / 'support_membership.json', t.support_membership(self.data, h.nested_supports(h.all_reference_groups(self.data),17)))
        self.args = SimpleNamespace(hierarchy=self.hierarchy, output=self.root/'training', epochs=2, batch_size=3, embedding_dimension=8, lr=.001, metadata_dropout=.15, consistency_weight=.5, seeds=[17], support_counts=[1,3])

    def load(self): return t.CachedViews(self.data, self.augmentation)

    def change_npz(self, filename, key, edit):
        path = self.augmentation / filename
        with np.load(path, allow_pickle=False) as z: payload = {k:z[k] for k in z.files}
        edit(payload[key]); np.savez_compressed(path, **payload)

    def test_sample_parent_and_repeatability(self):
        views = self.load(); ids = np.arange(self.data.n)
        v, mask = views.sample(self.data, ids, np.random.default_rng(7))
        w, _ = views.sample(self.data, ids, np.random.default_rng(7))
        torch.testing.assert_close(v,w); self.assertTrue(mask.all())
        for i, row in enumerate(v):
            self.assertTrue(torch.isclose(views.vectors[views.offsets[i]:views.offsets[i+1]], row).all(1).any())
        with self.assertRaisesRegex(ValueError,'Only reference'): views.sample(self.data,[self.data.n],np.random.default_rng(7))

    def test_nonreference_view_rejected(self):
        self.change_npz('view_vectors.npz','parent_row',lambda x:x.__setitem__(0,self.data.n))
        with self.assertRaisesRegex(ValueError,'non-reference'): self.load()

    def test_metadata_tampering_rejected(self):
        path = self.augmentation/'augmentation_manifest.jsonl'; rows=t.jsonl(path); rows[0]['metadata']['style']='changed'
        path.write_text('\n'.join(json.dumps(row) for row in rows)+'\n')
        with self.assertRaisesRegex(ValueError,'metadata mismatch'): self.load()

    def test_pooled_validation_tampering_rejected(self):
        self.change_npz('occurrence_vectors.npz','pooled',lambda x:x.__setitem__(-1,-x[-1]))
        with self.assertRaisesRegex(ValueError,'changed validation'): self.load()

    def test_support_mismatch_rejected(self):
        c.write_json(self.hierarchy/'seed-17'/'support_membership.json',{})
        with self.assertRaisesRegex(ValueError,'support selection'): t.run(self.data,self.load(),self.args)
        self.assertFalse(self.args.output.exists())

    def test_full_training_matched_budgets_and_queries(self):
        views=self.load(); before=self.data.x.clone(); metadata=self.data.m.clone(); hashes=views.hashes.copy()
        result=t.run(self.data,views,self.args); self.assertEqual(len(result),16)
        for modality in ('visual','fused'):
            for strategy in t.STRATEGIES:
                path=self.args.output/'seed-17'/f'{modality}_{strategy}'
                report=json.loads((path/'training.json').read_text()); self.assertEqual(report['updates'],4); self.assertEqual(report['parent_draws'],12); self.assertEqual(report['supervised_views'],24)
                self.assertEqual(report['history'][0]['sampled_synthetic_parents'],6 if strategy in ('sampled','consistency') else 0)
                self.assertGreater(report['history'][0]['consistency'],0) if strategy=='consistency' else self.assertEqual(report['history'][0]['consistency'],0)
                with np.load(path/'original_gallery'/'occurrence_embeddings.npz') as x, np.load(path/'pooled_gallery'/'occurrence_embeddings.npz') as y:
                    np.testing.assert_array_equal(x['combined'][self.data.n:],y['combined'][self.data.n:])
                with np.load(path/'original_gallery'/'support-3'/'symbol_embeddings.npz') as x:
                    self.assertTrue((x['support_rows']<self.data.n).all()); self.assertEqual(len(set(x['support_rows'].tolist())),len(x['support_rows']))
        torch.testing.assert_close(self.data.x,before); torch.testing.assert_close(self.data.m,metadata)
        self.assertEqual(hashes,{name:c.sha(self.augmentation/name) for name in t.INPUT_FILES})
        self.assertTrue((self.args.output/'summary.csv').is_file())


if __name__=='__main__': unittest.main()
