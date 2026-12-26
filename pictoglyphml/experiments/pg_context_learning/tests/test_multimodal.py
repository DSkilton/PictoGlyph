import csv
import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from pictoglyphml.experiments.pg_context_learning import multimodal as m
from pictoglyphml.experiments.pg_extended_research.common import sha


def _fixture(root):
    manifest = root/'releases/hiragana-v1-approved/manifest.csv'
    manifest.parent.mkdir(parents=True)
    images = root/'releases/hiragana-v1-candidate'
    images.mkdir()
    specimens = [('train', 'あい'), ('train', 'いあ'), ('validation', 'あう'), ('validation', 'いあ'), ('test', 'ゐ')]
    groups, rows = [], []
    for i, (split, letters) in enumerate(specimens):
        group = f'm{i}'
        groups.append(dict(group=group, split=split, tokens=list(letters), region=str(i%2), material='paper'))
        for c in letters:
            path = images/f'{len(rows)}.png'
            digest = 'f'*64
            if split != 'test':
                Image.new('L', (7, 11), 32*len(rows)).save(path)
                digest = sha(path)
            rows.append(dict(id=group+c, group=group, label=f'classical-hiragana:U+{ord(c):04X}',
                             image_path=path.name, sha256=digest, training_approved=str(split != 'test'), partition=split))
    with manifest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return groups[:2], groups[2:4], sha(manifest)


def _greek():
    groups = [dict(group=str(i), split='train' if i < 2 else 'validation', ordered=True,
                   sequences=[list('αβαγ'), list('βγα')], region=str(i%2)) for i in range(4)]
    return groups[:2], groups[2:]


class P33Tests(unittest.TestCase):
    def test_release_hash_selected_groups_and_missing_reserved_image(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            train, val, digest = _fixture(root)
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                m._photographs(root, train, val, 'full')
            with patch.object(m, 'RELEASE_SHA', digest):
                with self.assertRaisesRegex(ValueError, 'Incomplete'):
                    m._photographs(root, train[:1], val, 'full')
                with self.assertRaisesRegex(ValueError, 'Incomplete'):
                    m._photographs(root, train, val[:1], 'selected-17')
                few, first = m._photographs(root, train[:1], val, 'selected-17')
                full, second = m._photographs(root, train, val, 'full')
                self.assertEqual((len(few.keys), len(full.keys)), (2, 4))
                self.assertEqual(first.digest(val), second.digest(val))
                (root/'releases/hiragana-v1-candidate/0.png').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    m._photographs(root, train, val, 'full')

    def test_cannot_mix_groups_or_use_reserved(self):
        train, val = _greek()
        with self.assertRaisesRegex(ValueError, 'leakage'):
            m._guard(train, [dict(val[0], group='0')])
        with self.assertRaisesRegex(ValueError, 'development'):
            m._guard(train, [dict(val[0], split='test')])

    def test_held_fields_never_fit_and_missing_receives_zero(self):
        item = dict(date_min=199, date_max=201, region='Athens', evidence='irrelevant')
        visible = m._catalogue(item)
        self.assertEqual(visible, [('region', 'Athens'), None, None, None])
        _, held, values = m._encoded([visible], [m._catalogue(dict(region='Rome'))])
        self.assertEqual(values, [('region', 'Athens')])
        self.assertEqual(held.sum(), 0)

    def test_reviewed_period_backfills_unknown_date_bin_without_collisions(self):
        dated = m._catalogue(dict(date_min=205, date_max=248, period='1'))
        fallback = m._catalogue(dict(date_min=199, date_max=201, period='1'))
        self.assertEqual(dated[2], ('period', 1))
        self.assertEqual(fallback[2], ('reviewed_period', '1'))
        _, held, _ = m._encoded([dated, fallback], [m._catalogue(dict(period='1')), dated])
        self.assertNotEqual(held[0, 2], held[1, 2])
        self.assertTrue((held[:, 2] > 0).all())

    def test_unseen_miss_equal_weight_metric(self):
        result = m._metrics('fixture', 's', 12, np.array([0,1,-1]), np.array([0,0,2]),
                            {'image': np.array([[0,1],[1,0],[0,1]])})
        metrics = {r['metric']: r['value'] for r in result}
        self.assertEqual(metrics, {'top1': 2/3, 'top3': 2/3, 'equal_group_top1': .5})

    def test_no_sequences_in_unordered_groups_and_no_cross_boundary(self):
        train, val = _greek()
        with self.assertRaisesRegex(ValueError, 'verified sign order'):
            m._simulation([dict(val[0], ordered=False)], False)
        with patch.object(m, '_glyph', return_value=np.zeros((32,32), dtype='uint8')):
            data = m._simulation(val, False)
            self.assertEqual(data.adjacent[:3], [('α','α'), ('β','γ'), ('β','α')])
            self.assertEqual(len(data.keys), 6)
            np.testing.assert_array_equal(m._simulation(train, True).images[3:], m._simulation(train[1:], True).images)
        with patch.object(m, '_glyph', side_effect=m.UnsupportedTypeface('font')):
            blocked = m.simulation(train, val, 'cpu', None)
            self.assertEqual(blocked[0]['status'], 'BLOCKED_DATA')

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'CPU Torch required')
    def test_real_and_simulated_with_held_relabelling(self):
        import torch
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as work, patch.object(m, 'EPOCHS', 1):
            root = Path(work)
            train, val, digest = _fixture(root)
            greek_train, greek_val = _greek()
            with patch.object(m, 'RELEASE_SHA', digest):
                results = m.run(root, train, val, 'full', 'cpu', root, greek_train, greek_val)
                sample, held = m._photographs(root, train, val, 'full')
                m._fit(train, val, (sample, replace(held, letters=['?']*4)), 'cpu', root, 'other')
            self.assertEqual({r['dataset'] for r in results}, {'hiragana-photos', 'sicily-greek-synthetic'})
            for dataset in ('hiragana-photos', 'sicily-greek-synthetic'):
                metadata = json.loads((root/f'{dataset}.json').read_text())
                with np.load(root/f'{dataset}.npz', allow_pickle=False) as arrays:
                    self.assertEqual('neighbours' in arrays, dataset == 'sicily-greek-synthetic')
                    total = sum(arrays[key] for key in metadata['contribution_order'])
                    np.testing.assert_allclose(total, arrays['total_logit'], atol=1e-5)
                    if dataset == 'hiragana-photos':
                        self.assertEqual(metadata['validation_supported'], 3)
                        with np.load(root/'other.npz', allow_pickle=False) as other:
                            np.testing.assert_array_equal(other['total_logit'], arrays['total_logit'])
                            np.testing.assert_array_equal(other['combined'], arrays['combined'])
