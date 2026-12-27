import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pictoglyphml.experiments.pg_sign_investigation import robust


def row(name, split, *sequences):
    return dict(group=name, split=split, ordered=True, sequences=[list(s) for s in sequences],
                tokens=[t for s in sequences for t in s])


class RobustTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.stage = Path(temp.name)
        self.train = [row('g1', 'train', 'ABCD', 'PQRS'), row('g2', 'train', 'ABCF', 'TTTT'),
                      row('g3', 'train', 'AXXD'), row('g4', 'train', 'ABXY'), row('g5', 'train', 'BEFG')]
        self.val = [row('v1', 'validation', 'ABCDxy', 'YZ'), row('v2', 'validation', 'ABCDEBCD')]

    def audit(self, name):
        return json.loads((self.stage / (name+'.json')).read_text())

    def test_guards_remove_whole_parent_and_preserve_validation(self):
        rows = robust.p59('x', self.train, self.val, 'cpu', self.stage, self.train)
        self.assertEqual(self.audit('x-exact')['excluded_full_parents'], ['g1'])
        self.assertEqual(self.audit('x-guarded')['excluded_full_parents'], ['g1', 'g2'])
        self.assertEqual(self.audit('x-guarded')['train']['complete_windows'], 3)
        control = self.audit('x-guarded')['size_control']
        self.assertEqual((control['parents'], control['windows'], len(control['top1_draws'])), (3, 3, 19))
        self.assertEqual(self.audit('x-robust')['validation']['discarded_signs'], 4)
        self.assertEqual({r['n'] for r in rows if r['metric'] == 'top1'}, {6})
        self.assertEqual(len({r['eval_sha256'] for r in rows if r['metric'] == 'top1'}), 1)
        self.assertEqual(self.audit('x-robust')['subsets']['unseen_formula']['n'], 2)
        self.assertEqual(self.audit('x-robust')['subsets']['unseen_triple']['n'], 1)

    def test_subset_definitions_frozen_but_small_arm_trains_on_its_own_inventory(self):
        full = robust.p59('x', self.train, self.val, 'cpu', self.stage, self.train)
        selected = robust.p59('x', self.train[2:3], self.val, 'cpu', self.stage, self.train)
        self.assertEqual(self.audit('x-guarded')['excluded_full_parents'], ['g1', 'g2'])
        self.assertEqual(self.audit('x-robust')['unseen_targets'], 6)
        self.assertTrue(all(r['train_n'] == 1 for r in selected))
        def identities(rows):
            return {(r['dataset'], r['method'], r['metric']): (r['n'], r['eval_sha256']) for r in rows}
        self.assertEqual(identities(selected), identities(full))

    def test_shuffle_invariants(self):
        x = np.arange(80).reshape(-1, 4)
        for method, axis in [('slot_shuffle', 0), ('shuffled', 1)]:
            y = robust._shuffle(x, method, np.random.default_rng(59))
            self.assertFalse(np.array_equal(x, y))
            np.testing.assert_array_equal(np.sort(x, axis=axis), np.sort(y, axis=axis))

    def test_ties_and_unseen_signs(self):
        windows = np.array([[0, 1, 2, 3]])
        q = np.array([[-1, -1, 1], [-1, -1, -1], [0, 2, 1]])
        values = robust._context(windows, np.full(4, .25), q, 'cpu')
        np.testing.assert_allclose(values, [[.25, 0., 1.], [.75, 0., 1.]])

    def test_group_bootstrap_keeps_all_queries_for_each_parent(self):
        scores = dict(real=np.array([1., 1., 1., 0.]), control=np.array([0., 0., 0., 1.]))
        paired = robust._paired(['a', 'a', 'a', 'b'], scores, 'real')['control']
        self.assertEqual((paired['gain'], paired['interval95']), (.5, [-1., 1.]))
        single = robust._paired(['a']*4, scores, 'real')['control']
        self.assertIsNone(single['interval95'])
        self.assertEqual(single['resamples'], 0)

    def test_machine_is_independent_and_order_sensitive(self):
        train = [row(f't{i}', 'train', 'ABCD') for i in range(240)]
        held = [row(f'h{i}', 'validation', 'QRST') for i in range(50)]
        a = robust._machine(train, held, train)
        b = robust._machine(train[:20], self.val*25, train)
        self.assertEqual(a[1], b[1])
        self.assertEqual(a[0][:20], b[0])
        rows = robust.p59('sicily-greek', train, held, 'cpu', self.stage, train)
        machine = {r['method']: r['value'] for r in rows if r['dataset']=='synthetic-checksum-robust' and r['metric']=='top1'}
        self.assertGreater(machine['context'], .95)
        self.assertGreater(machine['context'], machine['shuffled'])
        self.assertGreater(machine['context'], machine['slot_shuffle'])

    def test_role_profiles_hold_out_sign_position_and_ignore_singletons(self):
        train = [row(f'p{i}', 'train', 'ABBC', 'Z') for i in range(12)]
        held = [row('v1', 'validation', 'ABBC'), row('v2', 'validation', 'ABC', 'X')]
        rows = robust.p60('y', train, held, 'cpu', self.stage, train)
        audit = self.audit('y-roles')
        self.assertEqual(audit['n'], 7)
        self.assertEqual(audit['profiles'][0]['parents'], 12)
        self.assertEqual(audit['profiles'][0]['counts'], [12, 0, 0])
        self.assertEqual(audit['profiles'][0]['expected'], [3., 6., 3.])
        values = {r['method']: r['value'] for r in rows if r['metric'] == 'balanced_accuracy'}
        self.assertEqual(values['role_profile'], 1.)
        self.assertGreater(values['role_profile'], values['shuffled'])
        self.assertGreater(values['role_profile'], values['length_only'])
        changed = [row('v1', 'validation', 'XXXX'), row('v2', 'validation', 'PPP')]
        rows = robust.p60('y', train, changed, 'cpu', self.stage, train)
        self.assertEqual(audit['profiles'], self.audit('y-roles')['profiles'])
        self.assertEqual(self.audit('y-roles')['unseen_signs'], 7)
        values = [r['value'] for r in rows if r['metric']=='top1']
        np.testing.assert_allclose(values, values[0])

    def test_blocked_panels_and_protected_partitions(self):
        for method in [robust.p59, robust.p60]:
            held = [row('v', 'validation', 'A', 'B')]
            rows = method('x', self.train, held, 'cpu', self.stage, self.train)
            self.assertTrue(all(r['status']=='BLOCKED_DATA' and r['n']==0 for r in rows))
            for edit in [dict(split='test'), dict(group='g1'), dict(ordered=False), dict(tokens=[])]:
                with self.assertRaises(ValueError):
                    method('x', self.train, [dict(held[0], **edit)], 'cpu', self.stage, self.train)
        rows = robust.p59('x', self.train[:1], self.val, 'cpu', self.stage, self.train)
        self.assertTrue(all(r['status']=='BLOCKED_DATA' for r in rows if r['dataset']=='x-guarded'))

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch optional for CPU replay')
    def test_torch_and_numpy_paths_and_original_p51_agree(self):
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu:0'
        for method in (robust.p59, robust.p60):
            cpu = method('x', self.train, self.val, 'cpu', self.stage, self.train)
            accelerated = method('x', self.train, self.val, device, self.stage, self.train)
            np.testing.assert_allclose([r['value'] for r in cpu if r['value'] is not None],
                                       [r['value'] for r in accelerated if r['value'] is not None])
        old = robust.order._window_panel('x', self.train, self.val, device, self.stage, False)
        new = robust.p59('x', self.train, self.val, 'cpu', self.stage, self.train)
        for original in old:
            if original['method'] in {'context', 'shuffled', 'frequency'}:
                actual = next(r for r in new if r['dataset']=='x-robust' and r['method']==original['method']
                              and r['metric']==original['metric'])
                self.assertAlmostEqual(original['value'], actual['value'])
                self.assertEqual(original['eval_sha256'], actual['eval_sha256'])
