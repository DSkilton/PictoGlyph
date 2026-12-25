import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pictoglyphml.experiments.pg_evidence_fusion import photographs as pg
from pictoglyphml.experiments.pg_extended_research.common import json_write, sha


def _fixture(root):
    arms = ['selected-17','full']
    json_write(root/'run.json',dict(reserved_test_evaluated=False, samples=[17], shapes=['square','scratch']))
    state = dict(reserved_test_evaluated=False, status='FINISHED', image_evaluation_requested=True, studies={},
                 sources=dict(hiragana=dict(release_sha256=pg.RELEASE_SHA, context_sha256=pg.CONTEXT_SHA)))
    for shape in ['square','scratch']:
        name = f'image-{shape}-s17'
        study = state['studies'][name] = {}
        folder = root/name
        folder.mkdir()
        result = dict(arms={}, checksums={}, reserved_test_evaluated=False)
        for arm in arms:
            val = dict(groups=3, group_sha256=pg.fingerprint(['a','b','c']))
            truth = np.zeros(12,dtype=int)
            data = dict(groups=np.repeat(['a','b','c'],4), truth=truth)
            for method in pg.SAVED:
                data[method] = np.full(12,int((method in ('restored', 'prototype')) != (shape=='square')))
            data['clean'] = truth
            base = data['integrated'] == truth
            scores = {}
            for key in pg.SAVED:
                yes = data[key] == truth
                scores[key] = dict(top1=yes.mean(),fixed=int((yes & ~base).sum()),broken=int((~yes & base).sum()))
            meta = dict(status='COMPLETE',metric='image_top1',shape=shape,seed=17,ratio=.4,n=12,
                        validation_keys_sha256='f'*64,pilot=1,ablations=scores)
            study[arm] = dict(train=dict(groups=2 if arm=='full' else 1),validation=val,P18=meta)
            result['arms'][arm] = meta
            path = folder / (arm+'.npz')
            np.savez(path,**data)
            result['checksums'][path.name] = sha(path)
        json_write(folder/'results.json', result)
        (root/(name+'.sha256')).write_text(sha(folder/'results.json'))
    json_write(root/'summary.json',state)


class PhotographTests(unittest.TestCase):
    def test_refuse_corrupt_or_misaligned_archives(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture(root)
            folder = root/'image-square-s17'
            archive = folder/'full.npz'
            with archive.open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                pg._inputs(root)
            with np.load(archive) as f:
                data = dict(f)
            np.savez(archive,**(data | dict(groups=data['groups'][::-1])))
            results = json.loads((folder/'results.json').read_text())
            results['checksums'][archive.name] = sha(archive)
            json_write(folder/'results.json',results)
            (root/(folder.name+'.sha256')).write_text(sha(folder/'results.json'))
            with self.assertRaisesRegex(ValueError,'Unmatched groups'):
                pg._inputs(root)
            state = json.loads((root/'summary.json').read_text())
            json_write(root/'summary.json',state | dict(reserved_test_evaluated=True))
            with self.assertRaisesRegex(ValueError,'non-development'):
                pg._inputs(root)


@unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch unavailable')
class GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch
        torch.set_num_threads(cls.threads)

    def test_group_exclusion_and_unsupported_scoring(self):
        groups = np.tile(np.repeat([0,1,2],4),2)
        shapes = np.repeat([0,1],12)
        votes = np.tile([0,1,1,0,0], (24,1))
        base = pg._crossfit(votes, votes[:,3], shapes, groups, shapes,'cpu')
        targets = np.where(groups == 0, 1-shapes, shapes)
        other = pg._crossfit(votes, votes[:,3], shapes, groups, targets,'cpu')
        self.assertEqual(base[1],[16]*3)
        for key in pg.GATES:
            np.testing.assert_array_equal(base[0][key][groups==0],other[0][key][groups==0])
        np.testing.assert_array_equal(base[2][0], other[2][0])
        self.assertEqual(pg._score(np.array([1,0]),np.array([-1,0]),np.array([1,0]),np.array([0,1]))['top1'],.5)

    def test_gate_beats_constant_on_opposing_damage_controls(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture(root)
            out = root/'results'
            out.mkdir()
            result = pg.run(root,'cpu',17,out)
            self.assertTrue((out/'image-gates.csv').is_file())
            self.assertIn('damage_square', (out/'image-coefficients.csv').read_text())
            self.assertEqual(set(result),{'full','selected-17'})
            for r in result.values():
                p = r['P21']
                self.assertEqual((p['n'],p['predictions']),(12,24))
                self.assertEqual((p['value'],p['baseline']),(1.,.5))
                self.assertEqual(p['ablations']['agreement_gate']['top1'],.5)
                self.assertEqual(p['ablations']['adaptive_gate']['fixed'],12)
                self.assertNotIn('clean',p['experts'])
