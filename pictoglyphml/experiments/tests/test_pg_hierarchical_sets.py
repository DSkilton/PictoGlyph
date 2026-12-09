import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from pictoglyphml.experiments import pg_symbol_sets as h
from pictoglyphml.experiments import pg_research_common as c
from test_pg_research_dropins import synthetic


class HierarchyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source_rows, _ = synthetic(self.root)
        self.data = c.load(SimpleNamespace(cache=self.root, dataset=None, device='cpu'))

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, name):
        return SimpleNamespace(cache=self.root, dataset=None, device='cpu', output=self.root / name, seeds=[17], batch_size=8, lr=.001, metadata_dropout=.15, occurrence_epochs=1, set_epochs=1, embedding_dimension=8, support_counts=[1, 3, 5, 10], episodes=2, shots=3, queries=2, ways=4, no_tensorboard=True)

    def test_supports_nested_and_document_independent(self):
        groups = h.all_reference_groups(self.data)
        supports = h.nested_supports(groups, 17)
        self.assertEqual(supports, h.nested_supports(groups, 17))
        for label, ids in supports.items():
            self.assertEqual(len(ids), 6)
            self.assertTrue(all(i < self.data.n and self.data.y[i] == label for i in ids))
            self.assertEqual(len({self.data.rows[i]['document_component'] for i in ids}), len(ids))
            self.assertEqual(ids[:1], ids[:3][:1])

    def test_set_encoder_permutation_and_singleton(self):
        torch.manual_seed(3)
        z = torch.randn(8, 8)
        labels = torch.tensor([0, 1, 0, 2, 0, 2, 1, 2])
        perm = torch.randperm(8)
        for attention in (False, True):
            model = h.HierarchicalSetEncoder(8, attention).eval()
            a, w = model.pool(z, labels, 3)
            b, wp = model.pool(z[perm], labels[perm], 3)
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(w[perm], wp)
            torch.testing.assert_close(torch.zeros(3).index_add_(0, labels, w), torch.ones(3))
            torch.testing.assert_close(model.pool(z, torch.arange(8), 8)[0], model.query(z))
            with self.assertRaises(ValueError): model.pool(z, labels, 4)

    def test_shuffling_is_partition_safe(self):
        order = h.context_permutation(self.data.n, len(self.data.rows), 17)
        self.assertEqual(set(order[:self.data.n]), set(range(self.data.n)))
        self.assertEqual(set(order[self.data.n:]), set(range(self.data.n, len(self.data.rows))))
        self.assertFalse(np.array_equal(order, np.arange(len(order))))

    def test_conservative_metrics(self):
        scores = torch.tensor([[.5,.5], [.8,.2], [.8,.2]])
        result = h.conservative_metrics(scores, torch.tensor([0, 0, -1]), [0, 1], ['a','a','unknown'])
        self.assertEqual(result['unsupported'], 1)
        self.assertEqual(result['top_score_tied_queries'], 1)
        self.assertAlmostEqual(result['top_1'], 1/3)
        self.assertAlmostEqual(result['mrr'], .5)

    def test_nonreference_support_refused(self):
        supports = h.nested_supports(h.all_reference_groups(self.data), 17)
        supports[0][0] = self.data.n
        with self.assertRaisesRegex(ValueError, 'Non-reference'): h.evaluate_sets(self.data, self.data.x, None, supports, [1], [], self.root)

    def test_full_hierarchy(self):
        args = self.args('results')
        args.support_counts = [1, 3, 10]
        result = h.hierarchical_main(args)
        self.assertEqual(len(result['aggregate']), 9)
        self.assertIsNone(result['aggregate']['deep_fused']['10']['common_cohort_fixed_gallery'])
        directory = args.output / 'seed-17'
        index = [json.loads(line) for line in (args.output / 'occurrence_index.jsonl').read_text().splitlines()]
        self.assertEqual(len(index), 36)
        self.assertFalse(any(r['partition'] == 'test' for r in index))
        with np.load(directory / 'occurrence_fused' / 'embeddings.npz', allow_pickle=False) as z:
            self.assertEqual(z['combined'].shape, (36, 8))
            self.assertEqual(z['metadata'].shape, (36, 8))
            self.assertEqual(z['visual'].shape, (36, 8))
        with np.load(directory / 'attention_fused' / 'support-10' / 'symbol_embeddings.npz', allow_pickle=False) as z:
            self.assertEqual(z['vectors'].shape, (4, 8))
            self.assertTrue((z['support_rows'] < 24).all())
            self.assertEqual(len(z['support_rows']), 24)
            for cls in range(4):
                self.assertAlmostEqual(float(z['weights'][z['support_class'] == cls].sum()), 1, places=5)
        with np.load(directory / 'visual_mean' / 'support-1' / 'symbol_embeddings.npz') as z:
            a = z['support_rows'].copy()
        with np.load(directory / 'fused_mean' / 'support-3' / 'symbol_embeddings.npz') as z:
            self.assertEqual(a.tolist(), z['support_rows'][::3].tolist())
        self.assertEqual(result['per_seed'][0]['deep_fused']['10']['classes_with_requested_support'], 0)
        self.assertEqual(result['per_seed'][0]['deep_fused']['1']['all_classes']['queries'], 12)

    def test_constant_metadata_skips_context_arms(self):
        from unittest.mock import patch
        self.data.m[:] = 1
        args = self.args('constant'); args.support_counts = [1, 3]
        args.output.mkdir()
        with patch.object(c, 'initialise', return_value=self.data):
            result = h.hierarchical_main(args)
        self.assertIsNotNone(result['metadata_arms_skipped'])
        self.assertEqual(set(result['aggregate']), {'raw_visual_mean','visual_mean','deep_visual'})
        self.assertIsNotNone(result['aggregate']['deep_visual']['3']['common_cohort_fixed_gallery'])


if __name__ == '__main__': unittest.main()
