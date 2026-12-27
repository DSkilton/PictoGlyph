import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_translation_research import polyglot as p


def fixture(n=18):
    data = {lang: [] for lang in p.LANGUAGES}
    for i in range(n):
        for language in p.LANGUAGES:
            data[language].append({'grc': 'ένα . δύο ' + chr(945 + i),
                                   language: f'{language}a {language}b {chr(65 + i)} .',
                                   'alignment': '0-0S 2-1S 3-2P'})
    return data


class PolyglotTests(unittest.TestCase):
    def test_possible_and_multi_links_disqualify_both_ends(self):
        a = ('a', 'b', 'c', '')
        self.assertEqual(p._strict(a, a, '0-0S 1-1S 2-2S 1-2P 3-3S'), {(0, 0)})
        self.assertEqual(p._strict(a, a, '0-0S 0-3S'), set())
        for case in ('1-2S 1-2P', '1-4S', '1-2', '-1-1P'):
            with self.assertRaises(ValueError):
                p._strict(a, a, case)

    def test_repeated_pairs_intersect_and_do_not_create_triples(self):
        gold = fixture(4)
        gold['eng'].append(dict(gold['eng'][0], alignment='0-0S 2-1P 3-2P'))
        pairs, pivots, groups = p._inventory(gold)
        self.assertEqual((len(pairs['eng']), len(pivots), len(groups)), (4, 3, 4))
        self.assertEqual(pairs['eng'][0].links, ((0, 0),))
        self.assertNotIn(0, {t.rows[0] for t in pivots})

    def test_components_are_transitive_across_editions_and_scripts(self):
        gold = fixture(4)
        gold['lat'][1]['lat'] = gold['lat'][0]['lat'].upper()
        gold['eng'][1]['eng'] = gold['eng'][2]['eng']
        pairs, _, groups = p._inventory(gold)
        self.assertEqual(len(groups), 2)
        self.assertEqual(pairs['por'][2].group, pairs['lat'][0].group)
        self.assertNotEqual(pairs['lat'][0].group, pairs['eng'][3].group)

    def test_pivot_uses_compatible_paths_and_rotates_supported_positions(self):
        x = np.array([[7., 99., -1.], [-1., 99., 7.]])
        y = np.array([[1., 0.], [99., 99.], [0., 1.]])
        a = np.array([[True, False, True], [True, False, True]])
        direct, valid = p._through((x, a), (y, a.T))
        control, usable = p._through((x, a), (y, a.T), True)
        np.testing.assert_equal(valid, usable)
        self.assertTrue(valid.all())
        np.testing.assert_equal(direct.argmax(axis=1), [0, 1])
        np.testing.assert_equal(control.argmax(axis=1), [1, 0])
        empty, valid = p._through((x, ~a), (y, a.T))
        self.assertFalse(valid.any())
        self.assertTrue(np.isfinite(empty).all())

    def test_ties_and_abstentions_in_both_directions(self):
        scores = np.array([[2., 2., 5.], [0., 0., 0.]])
        support = np.array([[True, True, False], [False, False, False]])
        methods = {'direct': (scores, support)}
        self.assertEqual(p._score(methods, 0, 0, False)['direct']['top1'], .5)
        self.assertEqual(p._score(methods, 0, 0, True)['direct']['top1'], 1.)
        self.assertTrue(p._score(methods, 1, 0, False)['direct']['abstain'])
        self.assertEqual(p._score(methods, 0, 2, False)['direct']['top3'], 0.)

    def test_hidden_links_cannot_change_direct_or_pivot_rankings(self):
        pairs, pivots, _ = p._inventory(fixture())
        for study, panel in [(False, pairs['lat']), (True, pivots)]:
            train, held = panel[:-2], panel[-2:]
            altered = [replace(r, links=((1, 0, 2),)) for r in held]
            a = p._ranker(train, held, 'cpu', study)(held[0].tokens)
            b = p._ranker(train, altered, 'cpu', study)(held[0].tokens)
            for method in a:
                for x, y in zip(a[method], b[method]):
                    np.testing.assert_equal(x, y)

    def test_fold_accounting_and_paired_arms(self):
        data = {'gold': fixture()}
        _, pivots, groups = p._inventory(data['gold'])
        with patch.object(p, 'PIVOT_COUNT', 36):
            with patch.object(p, 'EXPECTED', {lang: 36 for lang in p.LANGUAGES}):
                for phase in (p.p37, p.p38):
                    before = None
                    for arm in ('selected-17', 'full'):
                        with TemporaryDirectory() as tmp:
                            root = Path(tmp)
                            rows = phase(data, arm, 'cpu', root)
                            self.assertTrue(all(r['n'] == 36 for r in rows))
                            cohort = [r['eval_sha256'] for r in rows]
                            if before:
                                self.assertEqual(before, cohort)
                            before = cohort
                            for f in json.loads((root/'folds.json').read_text()):
                                self.assertFalse(set(f['train_groups']) & set(f['held_groups']))
                                self.assertEqual(len(f['train_groups']), 12 if arm == 'full' else 6)
                            self.assertEqual(len((root/'predictions.jsonl').read_text().splitlines()),
                                             72 if phase == p.p38 else 216)
        self.assertEqual(len(groups), len(pivots))
