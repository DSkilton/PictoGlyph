import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pictoglyphml.experiments.pg_discovery_research import gate


def photos(groups, offset):
    keys = [f'{r["group"]}-{k}' for r in groups for k in range(12)]
    group_ids = np.repeat(np.arange(len(groups)), 12)
    letters = list('ααββγγβγααβγ' * len(groups))
    rng = np.random.default_rng(offset)
    pixels = rng.integers(0, 255, size=(len(keys), 32, 32), dtype='uint8')
    adjacent = [('γ', 'β'), ('δ', 'α')] * (len(keys) // 2)
    return gate.appearance.image.Panel(keys, group_ids, letters, pixels, adjacent)


def groups():
    rows = [dict(group=f'<g{i}>', split='train' if i < 6 else 'validation',
                 date_min=12, date_max=23, material='stone', region='x') for i in range(8)]
    return rows[:6], rows[6:]


@unittest.skipUnless(find_spec('torch'), 'Requires PyTorch')
class GateTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        self.train, self.val = groups()
        self.sample, self.held = photos(self.train, 5), photos(self.val, 6)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.stage = Path(temp.name)

    def test_disjoint_calibration_complete_and_frozen(self):
        assignment = []
        for fold, votes, labels in gate._visual_folds(self.train, self.sample, 'cpu'):
            self.assertEqual(len(labels), len(fold) * 12)
            assignment.extend(fold)
            for i, r in enumerate(self.train):
                if r['group'] in fold:
                    isolated = self.sample.images.copy()
                    isolated[self.sample.groups == i] = 0
                    edited = self.sample.letters.copy()
                    for k in np.flatnonzero(self.sample.groups == i):
                        edited[k] = 'δ'
                    modified = replace(self.sample, letters=edited, images=isolated)
                    changed = next(m for f, m, _ in gate._visual_folds(self.train, modified, 'cpu') if f == fold)
                    self.assertEqual(votes.classes, changed.classes)
                    np.testing.assert_array_equal(votes.prior.numpy(), changed.prior.numpy())
        self.assertCountEqual(assignment, [r['group'] for r in self.train])

    def test_answers_only_score_and_recovers_fixed_controls(self):
        base = self.stage / 'base'
        base.mkdir()
        gate.appearance._recovery(self.train, self.val, self.sample, self.held, base, 'cpu')
        rows = gate._images(self.train, self.val, self.sample, self.held, 'cpu', self.stage)
        self.assertEqual(len({r['eval_sha256'] for r in rows}), 1)
        model = (self.stage / 'gate-fit.json').read_bytes()
        path = self.stage / 'sicily-greek-gate.npz'
        with np.load(path, allow_pickle=False) as archive, np.load(base / 'sicily-greek-recovery.npz') as raw:
            scores = {k: archive[k] for k in ['adaptive', 'adaptive_weights', 'static', 'contributions']}
            for k in ['combined', 'image_neighbours']:
                np.testing.assert_array_equal(archive[k], raw[k])
            values = archive['contributions']
            np.testing.assert_allclose(values[:, :-1].sum(1), values[:, -1], atol=2e-5)
            self.assertTrue(np.all((scores['adaptive_weights'] >= 0) & (scores['adaptive_weights'] <= 2)))
            self.assertGreater(np.ptp(scores['adaptive_weights'][:, 0]), 0)
            self.assertFalse(np.ptp(archive['static_weights'], axis=0).any())
        self.assertNotIn('<g6>', (self.stage / 'gate-examples.html').read_text())
        relabelled = replace(self.held, letters=['?'] * len(self.held.keys))
        updated = gate._images(self.train, self.val, self.sample, relabelled, 'cpu', self.stage)
        self.assertTrue(all(r['value'] == 0 for r in updated))
        self.assertEqual(model, (self.stage / 'gate-fit.json').read_bytes())
        with np.load(path, allow_pickle=False) as archive:
            for k, expected in scores.items():
                np.testing.assert_array_equal(expected, archive[k])

    def test_invalid_split_and_no_calibration(self):
        for edit in [dict(split='test'), dict(group=self.train[0]['group'])]:
            held = [dict(self.val[0], **edit), self.val[1]]
            with self.assertRaises(ValueError):
                gate._images(self.train, held, self.sample, self.held, 'cpu', self.stage)
        rows = gate._images(self.train[:1], self.val, photos(self.train[:1], 1), self.held, 'cpu', self.stage)
        self.assertEqual(rows[0]['status'], 'BLOCKED_DATA')

    def test_category_gate_held_labels_do_not_leak(self):
        def spans(rows):
            return [dict(group=r['group'], label=k, form=f, left=l, right='')
                    for r in rows for k, f, l in [('num', 'ι', ''), ('role', 'β', 'α')]]
        train, held = spans(self.train), spans(self.val)
        results = gate._categories(train, held, 'cpu', self.stage)
        self.assertEqual(next(r['abstentions'] for r in results if r['method'] == 'context'), 2)
        other = self.stage / 'other'
        other.mkdir()
        updated = gate._categories(train, [dict(r, label='unknown') for r in held], 'cpu', other)
        self.assertFalse(any(r['value'] for r in updated))
        self.assertEqual((self.stage / 'category-gate-fit.json').read_bytes(), (other / 'category-gate-fit.json').read_bytes())

        def predictions(folder):
            rows = [json.loads(s) for s in (folder / 'category-gate.jsonl').read_text().splitlines()]
            return [(r['weights'], {k: v['winners'] for k, v in r['decisions'].items()}) for r in rows]
        self.assertEqual(predictions(other), predictions(self.stage))
        with self.assertRaises(ValueError):
            gate._categories(train, train, 'cpu', other)
