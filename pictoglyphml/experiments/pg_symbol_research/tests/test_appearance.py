from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_symbol_research import appearance as a


def greek():
    groups = []
    for i, seq in enumerate(('αββαα', 'ααγβα', 'ββααβ', 'αβδγα', 'αβγαβ')):
        groups.append(dict(group=f'g{i}', split='train' if i < 3 else 'validation', ordered=True,
                           date_min=10, date_max=15, material='stone', region='A', sequences=[seq], tokens=list(seq)))
    return {'sicily-greek': groups}


def shape(letter, font):
    x = np.zeros((32, 32), np.uint8)
    x[ord(letter) % 16::3] = 255
    return x


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Requires PyTorch')
class AppearanceTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.stage = Path(scratch.name)
        font = patch.object(a.image, '_glyph', side_effect=shape)
        font.start()
        self.addCleanup(font.stop)

    def test_clustering_precedes_training_labels_and_unsupported_stay(self):
        train, val, sample, held = a._greek(greek(), 'full')
        first = a._clusters(train, val, sample, held, self.stage, 'cpu', 'one', 3)
        renamed = replace(sample, letters=sample.letters[::-1])
        a._clusters(train, val, renamed, held, self.stage, 'cpu', 'two', 3)
        self.assertEqual({r['n'] for r in first}, {6})
        with np.load(self.stage/'one.npz', allow_pickle=False) as x, np.load(self.stage/'two.npz') as y:
            for key in ('centres', 'cluster', 'train_cluster'):
                np.testing.assert_array_equal(x[key], y[key])
            self.assertEqual(x['clusters_credit'][x['truth'] < 0].tolist(), [0])
        self.assertEqual(json.loads((self.stage/'one.json').read_text())['supported'], 5)

    def test_unknown_metadata_has_no_vote_and_unordered_inputs_are_rejected(self):
        data = greek()
        for g in data['sicily-greek'][-2:]:
            g.update(region='unseen', material='unknown', date_min=0)
        a.p50(data, 'full', 'cpu', self.stage)
        with np.load(self.stage/'sicily-greek-recovery.npz', allow_pickle=False) as evidence:
            for key in ('material_vote', 'period_vote', 'locality_vote'):
                self.assertFalse(evidence[key].any())
            np.testing.assert_array_equal(evidence['combined'], evidence['image_neighbours'])
        data['sicily-greek'][-1]['ordered'] = False
        with self.assertRaises(ValueError):
            a.p50(data, 'full', 'cpu', self.stage)

    def test_frozen_predictions_contributions_and_ties(self):
        train, val, sample, held = a._greek(greek(), 'full')
        train_tied = replace(sample, letters=list('αβγ'*3))
        a._recovery(train, val, train_tied, held, self.stage, 'cpu')
        path = self.stage/'sicily-greek-recovery.npz'
        with np.load(path, allow_pickle=False) as x:
            np.testing.assert_allclose(x['prior_credit'], (x['truth'] >= 0) / 3)
            total = sum(x[k] for k in x.files if k.endswith('_vote') or k == 'log_prior')
            np.testing.assert_allclose(total, x['total'], atol=1e-5)
            before = x['combined']
        rows = a._recovery(train, val, train_tied, replace(held, letters=['?']*6), self.stage, 'cpu')
        with np.load(path, allow_pickle=False) as x:
            np.testing.assert_array_equal(before, x['combined'])
        self.assertTrue(all(r['value'] == 0 for r in rows))

    def test_equal_cohort_and_real_images_without_neighbours(self):
        data = greek()
        train, val, sample, held = a._greek(data, 'full')
        data['hiragana'] = [dict(row, ordered=False) for row in train+val]
        data['root'] = self.stage
        with patch.object(a.image, '_photographs', return_value=(replace(sample, adjacent=None), replace(held, adjacent=None))):
            rows = a.p46(data, 'full', 'cpu', self.stage)
        self.assertEqual({r['dataset'] for r in rows}, {'sicily-greek-clusters', 'hiragana-clusters'})
        selected = a.p50(data, 'selected-17', 'cpu', self.stage)
        self.assertEqual(selected[0]['eval_sha256'], rows[0]['eval_sha256'])
        data['sicily-greek'][0]['split'] = 'test'
        with self.assertRaises(ValueError):
            a.p46(data, 'full', 'cpu', self.stage)
