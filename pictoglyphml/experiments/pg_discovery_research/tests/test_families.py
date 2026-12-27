from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_discovery_research import families as f


def greek():
    rows = []
    for i, seq in enumerate(('αβγδα', 'βααβδ', 'γγβαβ', 'αδαβγ', 'γγγγγ', 'αβδαγ', 'αζβγα')):
        rows.append(dict(group=f'g{i}', split='train' if i < 5 else 'validation', ordered=True,
                         sequences=[seq], tokens=list(seq)))
    return {'sicily-greek': rows}


def glyph(letter, font):
    x = np.zeros((32, 32), dtype=np.uint8)
    x[ord(letter) % 7::7, :] = 255
    return x


@unittest.skipUnless(find_spec('torch'), 'Requires PyTorch')
class FamilyTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stage = Path(tmp.name)
        fonts = patch.object(f.image, '_glyph', side_effect=glyph)
        fonts.start()
        self.addCleanup(fonts.stop)

    def test_preserve_cohort_and_reject_unordered_or_test(self):
        rows = f.p53(greek(), 'full', 'cpu', self.stage)
        self.assertEqual({r['n'] for r in rows}, {6})
        self.assertIn('P53', (self.stage/'evidence.html').read_text())
        rows += f.p54(greek(), 'full', 'cpu', self.stage)
        self.assertEqual(len({r['eval_sha256'] for r in rows}), 1)
        data = greek()
        data['sicily-greek'][0]['ordered'] = False
        with self.assertRaises(ValueError):
            f.p53(data, 'full', 'cpu', self.stage)
        data['sicily-greek'][0]['split'] = 'test'
        with self.assertRaises(ValueError):
            f.p54(data, 'full', 'cpu', self.stage)

    def test_relabelling_held_changes_no_prediction_and_keeps_unseen(self):
        panels = f._printed(greek(), 'full', 'cpu')
        altered = replace(panels[3], letters=['?'] * len(panels[3].keys))
        for method, args, dataset, fields in [
            (f._fusion, (), 'sicily-greek-fusion', ['combined', 'visual', 'context', 'shuffled_context']),
            (f._variants, ('links',), 'links', ['linked', 'shuffled_links', 'own', 'frequency'])]:
            method(*panels, 'cpu', self.stage, *args)
            path = self.stage/(dataset+'.npz')
            with np.load(path, allow_pickle=False) as first:
                predictions = {name: first[name] for name in fields}
                self.assertEqual(first[fields[0] + '_credit'][first['truth'] < 0].tolist(), [0.])
                if dataset.endswith('fusion'):
                    np.testing.assert_allclose(first['total_vote'], first['prior_vote'] + first['shape_vote'] + first['sequence_vote'])
            rows = method(*panels[:3], altered, *panels[4:], 'cpu', self.stage, *args)
            self.assertEqual({r['value'] for r in rows}, {0})
            with np.load(path, allow_pickle=False) as second:
                for k in fields:
                    np.testing.assert_array_equal(predictions[k], second[k])

    def test_links_ignore_labels_exclude_self_and_preserve_null_graph(self):
        panels = f._printed(greek(), 'full', 'cpu')
        def graph(source):
            f._variants(*panels[:2], source, *panels[3:], 'cpu', self.stage, 'links')
            with np.load(self.stage/'links.npz', allow_pickle=False) as data:
                return data['links'], data['shuffled']
        links, control = graph(panels[2])
        self.assertTrue(all(i != j for i, j in enumerate(links)))
        self.assertTrue(all(i != j for i, j in enumerate(control)))
        self.assertEqual(sorted(np.bincount(links, minlength=len(links))), sorted(np.bincount(control, minlength=len(control))))
        new = graph(replace(panels[2], letters=list(reversed(panels[2].letters))))
        np.testing.assert_array_equal(links, new[0])
        np.testing.assert_array_equal(control, new[1])

    def test_all_other_expectation_handles_ties_and_unknown_signs(self):
        hist = np.array([[1, 0, 0], [2, 2, 1], [1, 0, 3]])
        queries = np.array([0, 1, 2, 1])
        targets = np.array([0, 1, 0, -1])
        np.testing.assert_allclose(f._expected_credit(hist, queries, targets, 1), [.25, 0, .75, 0])
        np.testing.assert_allclose(f._expected_credit(hist, queries, targets, 2), [1, .25, 1, 0])

    def test_cross_group_counts_do_not_include_same_group_pairs(self):
        sample = f._Crops(list('abcdef'), np.array([1,2,1,2,3,3]), list('abbabb'), '')
        y = np.array([0,1,1,0,1,1])
        members = np.array([0,0,1,1,1,2])
        links = np.array([1,0,1])
        records = f._cards(sample, members, f._hist(members, y, 3), list('ab'), y, links, links, np.zeros((3,3)))
        self.assertEqual(records[0]['different_group_pairs'], 4)
        self.assertEqual(records[0]['same_label_pairs'], 3)
        self.assertEqual(records[0]['across_group_agreement'], .75)
        self.assertEqual(records[2]['different_group_pairs'], 2)

    def test_hiragana_reuses_frozen_memberships_and_checks_release_order(self):
        data = greek()
        train, val, sample, held = f.appearance._greek(data, 'full')
        sample = replace(sample, adjacent=None)
        sample.keys[0] = '<script>'
        held = replace(held, adjacent=None)
        records, manifest = [], []
        for groups, panel in ((train, sample), (val, held)):
            for i, group in enumerate(groups):
                letters = [t for t, g in zip(panel.letters, panel.groups) if g == i]
                records.append(dict(group=group['group'], ordered=False, split=group['split'], tokens=letters))
            manifest.extend(dict(group=groups[i]['group'], label=f'U+{ord(t):04X}', partition=groups[i]['split'], id=k)
                            for i, t, k in zip(panel.groups, panel.letters, panel.keys))
        data.update(hiragana=records, root=self.stage, p46=self.stage)
        cache = self.stage/'P46-full'
        cache.mkdir()
        original = f.appearance._clusters(train, val, sample, held, cache, 'cpu', 'hiragana-clusters', 5)
        with patch.object(f.image, 'load_release', return_value=manifest), patch.object(f.image, '_pixels', side_effect=AssertionError):
            rows = f.p54(data, 'full', 'cpu', self.stage)
            hit = next(r for r in rows if r['dataset'] == 'hiragana-variants' and r['method'] == 'own' and r['metric'] == 'top1')
            self.assertEqual(hit['value'], original[0]['value'])
            self.assertEqual(hit['eval_sha256'], original[0]['eval_sha256'])
            review = (self.stage/'evidence.html').read_text()
            self.assertIn('&lt;script&gt;', review)
            self.assertNotIn('<script>', review)
            manifest[0]['id'] = 'changed'
            with self.assertRaisesRegex(ValueError, 'crop identities'):
                f._replay(data, 'full')
