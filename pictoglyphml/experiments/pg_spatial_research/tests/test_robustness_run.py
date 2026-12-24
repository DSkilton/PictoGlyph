import csv
import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.experiments.pg_extended_research.common import sha
from pictoglyphml.experiments.pg_spatial_research.tests.test_recognition_run import _train_fixture


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch unavailable')
class RobustnessRunTests(unittest.TestCase):
    def test_matrix_and_update_streams(self):
        import torch
        from pictoglyphml.experiments.pg_spatial_research.models import GridRestorer, composite
        from pictoglyphml.experiments.pg_spatial_research.robustness.experiment import schedule, trajectory, STEPS

        jobs = [dict(name=f'{m}-steps{t}-s{s}', seed=s, model=m, steps=t)
                for m, t in (('grid', 8), ('cnn', 1), ('nca', 8), ('nca', 16)) for s in (17, 42, 73)]
        tasks = list(schedule({'jobs': jobs}))
        self.assertEqual((len(tasks), sum(len(j['steps']) for j in tasks)), (180, 396))
        torch.set_num_threads(1)
        with torch.inference_mode():
            for stochastic in (False, True):
                net = GridRestorer(stochastic=stochastic)
                net.rule[-1].weight.normal_(std=.01)
                a, b, c = [torch.Generator().manual_seed(seed) for seed in (91723, 91723, 91724)]
                for n in (3, 2):
                    mask = (torch.rand(n, 1, 16, 16) > .5).float()
                    obs = torch.rand_like(mask) * (1 - mask)
                    initial = a.get_state()
                    replay = dict(trajectory(net, obs, mask, STEPS, a, c))
                    for step in (4, 8, 12, 16):
                        b.set_state(initial)
                        expected = composite(net(obs, mask, steps=step, generator=b), obs, mask)
                        self.assertTrue(torch.equal(replay[step], expected))
                    self.assertTrue(torch.equal(a.get_state(), b.get_state()))
                    self.assertTrue(all(torch.equal(v * (1 - mask), obs) for v in replay.values()))

    def test_provenance_resume_and_report(self):
        from pictoglyphml.experiments.pg_spatial_research.recognition.__main__ import main as recognise
        from pictoglyphml.experiments.pg_spatial_research.robustness.__main__ import main
        from pictoglyphml.experiments.pg_spatial_research.robustness.experiment import Experiment
        from pictoglyphml.experiments.pg_spatial_research.robustness.masks import mask_damage

        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            classifier, queue = _train_fixture(root)
            rec, out = root / 'recognition', root / 'robustness'
            recognise(['--output', str(rec), '--nca', str(queue), '--classifier', str(classifier), '--device', 'cpu'])
            original = {p: sha(p) for p in root.rglob('*') if p.is_file()}
            release = json.loads((rec / 'run.json').read_text())['release_sha256']
            args = ['--recognition', str(rec), '--output', str(out), '--release-sha256', release]
            resume = ['--output', str(out), '--resume']
            with self.assertRaisesRegex(ValueError, 'release'):
                main(args[:-1] + ['a'*64])
            self.assertFalse(out.exists())
            source = rec / 'cases/001.json'
            saved = source.read_bytes()
            source.write_bytes(saved + b' ')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                main(args)
            source.write_bytes(saved)
            with self.assertRaisesRegex(ValueError, 'separate output'):
                main(args + ['--output', str(rec / 'bad')])
            self.assertEqual(main(args + ['--limit', '1']), 0)
            progress = out / 'progress.json'
            self.assertEqual(json.loads(progress.read_text())['status'], 'PAUSED')
            self.assertTrue((out / 'p1-manuscripts.csv').is_file())
            self.assertFalse((out / 'summary.json').exists())
            first = out / 'jobs/001.json'
            saved = first.read_bytes()
            first.write_bytes(saved + b' ')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                main(resume)
            first.write_bytes(saved)
            with patch('pictoglyphml.experiments.pg_spatial_research.robustness.experiment.mask_damage',
                       wraps=mask_damage) as mock:
                self.assertEqual(main(resume), 0)
                self.assertEqual(mock.call_count, 15)
            self.assertEqual(first.read_bytes(), saved)
            self.assertEqual(json.loads(progress.read_text())['status'], 'COMPLETED')
            summary = json.loads((out / 'summary.json').read_text())
            self.assertIs(summary['reserved_test_evaluated'], False)
            self.assertEqual((summary['evaluations'], summary['replay_controls'], summary['warnings']), (63, 6, []))
            self.assertEqual(summary['retrieval_settings'], 15)
            report = (out / 'index.html').read_text(encoding='utf8')
            self.assertIn('P4', report)
            self.assertIn('Different sign', report)
            with (out / 'neighbours.csv').open(encoding='utf8', newline='') as stream:
                matches = list(csv.DictReader(stream))
                self.assertEqual(len(matches), 30)
                self.assertTrue(all(m['query_group'] != m['restored_group'] for m in matches))
            with patch.object(Experiment, 'run_job', side_effect=AssertionError('Already done')):
                self.assertEqual(main(resume), 0)
            self.assertTrue(all(sha(path) == digest for path, digest in original.items()))
            weight = classifier / 'best.pt'
            weight.write_bytes(weight.read_bytes() + b' ')
            with self.assertRaisesRegex(ValueError, 'checkpoint'):
                main(resume)
