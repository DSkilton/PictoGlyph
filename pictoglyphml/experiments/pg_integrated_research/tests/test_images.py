import importlib.util
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch unavailable')
class ImageTests(unittest.TestCase):
    def test_frozen_replay_paired_arms_and_verified_resume(self):
        from pictoglyphml.experiments.pg_contextual_research.__main__ import _task
        from pictoglyphml.experiments.pg_extended_research.common import sha
        from pictoglyphml.experiments.pg_integrated_research import images
        from pictoglyphml.experiments.pg_spatial_research import nca
        from pictoglyphml.experiments.pg_spatial_research.recognition.__main__ import main
        from pictoglyphml.experiments.pg_spatial_research.tests.test_recognition_run import _train_fixture

        plan = nca.plan

        def partial_pilot(args):
            args.max_validation = 1
            plan(args)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            recognition, out = root / 'recognition', root / 'integrated'
            out.mkdir()
            with patch.object(nca, 'plan', partial_pilot):
                classifier, queue = _train_fixture(root)
            self.assertEqual(main(['--nca', str(queue), '--classifier', str(classifier),
                                   '--output', str(recognition), '--device', 'cpu']), 0)
            rows = [dict(group=f'g{i}', tokens=[str(i % 2)], region=str(i % 3)) for i in range(8)]
            arms = dict(selected=rows[:2], full=rows[:6])
            digest = sha(root / 'release/manifest.csv')

            def run(task=_task):
                return images.run(recognition, out, arms, rows[6:], 17, ['square', 'scratch'], task,
                                  release_sha=digest, decode=str)

            def pause_once(output, name, build):
                result = _task(output, name, build)
                if name == 'image-square-s17':
                    (output / 'PAUSE').touch()
                return result

            with patch.object(images, 'mask_damage', wraps=images.mask_damage) as masks, self.assertRaises(images.Pause):
                run(pause_once)
            self.assertEqual([call.args[1].tolist() for call in masks.call_args_list], [[0], [1]])
            self.assertFalse((out / 'image-scratch-s17').exists())
            (out / 'PAUSE').unlink()
            with patch.object(images, '_build', side_effect=AssertionError('Bank rebuilt')):
                result = run()
            self.assertEqual(set(result), {'image-square-s17', 'image-scratch-s17'})
            for key, pair in result.items():
                self.assertEqual([pair[k]['train_images'] for k in ('selected', 'full')], [2, 6])
                self.assertEqual(pair['selected']['validation_keys_sha256'], pair['full']['validation_keys_sha256'])
                for arm, record in pair.items():
                    self.assertEqual((record['status'], record['n'], record['pilot']), ('COMPLETE', 2, 1))
                    self.assertEqual(record['replay'], key == 'image-square-s17')
                    with np.load(out / key / f'{arm}.npz', allow_pickle=False) as data:
                        self.assertEqual(set(data['groups']), {'g6', 'g7'})
                        self.assertEqual((data['integrated'] == data['truth']).mean(), record['value'])
            with patch.object(images, '_eval', side_effect=AssertionError('Completed image task repeated')):
                self.assertEqual(run(), result)
            with patch.dict(rows[6], tokens=['unknown']), self.assertRaisesRegex(ValueError, 'Catalogue counts'):
                run()
            with (out / 'image-square-s17/selected.npz').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'file changed'):
                run()
