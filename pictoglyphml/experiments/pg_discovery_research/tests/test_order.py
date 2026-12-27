import json
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_discovery_research import order


def row(key, side, *seqs):
    return dict(group=key, split=side, ordered=True, tokens=[x for s in seqs for x in s], sequences=[list(s) for s in seqs])


class OrderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.stage = Path(temp.name)
        self.train = [row(f'g{i}', 'train', 'ABABABA', 'BABA') for i in range(6)]
        self.val = [row('v', 'validation', 'ABAB', 'ABA', 'BABA')]

    def test_windows_preserve_breaks_and_exclude_tails(self):
        held = [row('v', 'validation', '012', 'ABCDEF', '12345678901', 'ZZ')]
        self.assertEqual([''.join(s) for g in order._runs(held, True) for s in g], ['ABCD', '1234', '5678'])
        cases = order._cases(held, True)
        self.assertEqual([(c[1], c[2]) for c in cases], [(1, 1), (1, 2), (2, 1), (2, 2), (2, 5), (2, 6)])
        self.assertEqual(order._coverage(held)['discarded_signs'], 10)
        self.assertTrue(set(cases) <= set(order._cases(held)))

    def test_blocked_panels_and_partition_guards(self):
        for change in [dict(split='test'), dict(split='train'), dict(group='g0'), dict(ordered=False), dict(tokens=[])]:
            with self.assertRaises(ValueError):
                order.external('x', self.train, [dict(self.val[0], **change)], 'cpu', self.stage)
        with self.assertRaises(ValueError):
            order.external('../x', self.train, self.val, 'cpu', self.stage)
        blocked = order.external('x', self.train[:1], [row('v', 'validation', 'AB', 'AB')], 'cpu', self.stage)
        self.assertTrue(blocked and all(r['status'] == 'BLOCKED_DATA' and r['n'] == 0 for r in blocked))
        partial = order.external('x', self.train[:1], self.val, 'cpu', self.stage)
        self.assertEqual({r['dataset'] for r in partial if r.get('status') == 'BLOCKED_DATA'}, {'x-discovery'})

    def test_training_only_search_includes_one_and_singletons(self):
        uniform = [[list(s) for s in product('AB', repeat=3)] for _ in range(6)]
        self.assertEqual(order._select(uniform, 'cpu')[0], 1)
        ordered = order._runs(self.train)
        choice, curve = order._select(ordered, 'cpu')
        self.assertEqual(choice, 2)
        self.assertGreater(curve[-1]['mean_log_lift'], 0)
        runs = [list('ABCDEFGF')]
        fit = order._fit(order._edges(*order._encode(order._inventory(runs), runs), 'cpu'))
        self.assertEqual([len(set(labels)) for labels in order._cuts(fit, 7).T], list(range(1, 8)))

    def test_intrinsic_screen_can_select_one_or_two_without_answers(self):
        def structure(runs):
            ids = order._inventory(runs)
            fit = order._fit(order._edges(*order._encode(ids, runs), 'cpu'))
            return order._structure(fit, ids, runs, 'cpu')[1]
        no_order = structure([list(s) for s in product('ABCD', repeat=3)])
        self.assertEqual(no_order['groups'], 1)
        runs = [list('ACBD'*25), list('ADBC'*25)] * 4
        found = structure(runs)
        self.assertEqual(len(found['global_null_maxima']), 19)
        self.assertEqual(found['groups'], 2)
        self.assertEqual({frozenset(g) for g in found['members']}, {frozenset('AB'), frozenset('CD')})

    def test_opaque_ids_no_held_targets_or_classes_in_fit(self):
        def run(validation):
            with patch.object(order.blind, '_letters', side_effect=AssertionError('External runs must be blind')):
                rows = order.external('sample', self.train, validation, 'cpu', self.stage)
            stats = json.loads((self.stage/'sample-groups.json').read_text())
            self.assertEqual(len({r['eval_sha256'] for r in rows if r['dataset'].endswith('window4')}), 1)
            return stats, next(r['value'] for r in rows if r['metric'] == 'top1' and r['method'] == 'discovered')
        original, accuracy = run(self.val)
        changed, altered = run([row('v', 'validation', 'AXXA', 'AXA', 'BXXB')])
        for method in ['discovered', 'global_shuffle', 'silhouette']:
            self.assertEqual(original[method], changed[method])
        self.assertEqual((original['n'], changed['n'], changed['unseen_targets']), (5, 5, 5))
        self.assertEqual((accuracy, altered), (1., 0.))

    def test_pairing_multi_character_ids_and_relabelling(self):
        values = order.external('a', self.train, self.val, 'cpu', self.stage)
        def recode(rows):
            return [row(r['group'], r['split'], *[['opaque-1' if x=='A' else 'opaque-0' for x in s] for s in r['sequences']]) for r in rows]
        coded = order.external('b', recode(self.train), recode(self.val), 'cpu', self.stage)
        np.testing.assert_allclose([r['value'] for r in values], [r['value'] for r in coded])
        audit = json.loads((self.stage/'b-groups.json').read_text())
        self.assertEqual(sorted(sum(audit['discovered']['members'], [])), ['opaque-0', 'opaque-1'])
        self.assertEqual(audit['global_shuffle']['groups'], next(r['value'] for r in coded if r['metric'] == 'groups' and r['method'] == 'global_shuffle'))

    def test_unknown_and_tied_targets(self):
        fit = order._fit(order._edges(np.array([0, 1, 2, 3]), np.arange(4), 'cpu'))
        cases = [('g', 0, 1, '?', '?', 'A'), ('g', 1, 1, '?', '?', '?')]
        credit = order._credit(order._inventory(['ABCD']), cases, fit)
        np.testing.assert_allclose(credit, [[.25, 0], [.75, 0]])

    def test_cohort_replay_and_alphabet_audit(self):
        data = {'sicily-greek': [row(f'g{i}', 'train', 'αβεδ'*3) for i in range(16)] + [row('v', 'validation', 'αβεδ'*3)]}
        for method in [order.p51, order.p52]:
            rows = [method(data, arm, 'cpu', self.stage) for arm in ['selected-17', 'full']]
            self.assertEqual([r['eval_sha256'] for r in rows[0]], [r['eval_sha256'] for r in rows[1]])
        stats = json.loads((self.stage/'sicily-greek-windows.json').read_text())
        self.assertEqual(len(stats['shuffled']['top1_draws']), 19)
        self.assertEqual(len(stats['global_shuffle']['adjusted_rand_draws']), 99)
