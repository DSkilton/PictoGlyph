import csv
import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pictoglyphml.experiments.pg_extended_research.common import json_write, sha
from pictoglyphml.experiments.pg_spatial_research import nca
from pictoglyphml.experiments.pg_spatial_research.tests.test_spatial import release


def _train_fixture(root):
    from pictoglyphml.experiments.pg_extended_research.__main__ import main as train
    from pictoglyphml.experiments.pg_spatial_research import restore

    images, manifest, lock = release(root)
    classifier, queue = root / 'classifier', root / 'queue'
    train(['vision', '--manifest', str(manifest), '--release-sha256', sha(manifest),
           '--image-root', str(images), '--output', str(classifier), '--device', 'cpu',
           '--cpu-threads', '1', '--size', '32', '--epochs', '1', '--batch-size', '2', '--workers', '0'])
    nca.plan(SimpleNamespace(command='plan', output=queue, manifest=manifest, release_sha256=sha(manifest),
                             image_root=images, gpu_lock=lock, max_train=6, max_validation=2, size=32,
                             epochs=1, patience=1, batch_size=2, workers=0, cpu_threads=1))
    path = queue / 'plan.json'
    plan = json.loads(path.read_text())
    plan['jobs'] = [j for j in plan['jobs'] if j['name'] in ('cnn-steps1-s17', 'nca-steps8-s17')]
    json_write(path, plan)
    for job in plan['jobs']:
        with patch('sys.argv', ['restore', '--plan', str(path), '--job', job['name'], '--device', 'cpu']):
            restore.main()
    return classifier, queue


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch unavailable')
class RecognitionRunTests(unittest.TestCase):
    def test_validation_replay_and_resume(self):
        from pictoglyphml.experiments.pg_spatial_research.models import ConvRestorer, GridRestorer
        from pictoglyphml.experiments.pg_spatial_research.recognition.__main__ import main
        from pictoglyphml.experiments.pg_spatial_research.recognition.evaluation import Evaluation

        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            classifier, queue = _train_fixture(root)
            out = root / 'evaluation'
            args = ['--nca', str(queue), '--classifier', str(classifier), '--output', str(out), '--device', 'cpu']
            evaluate = Evaluation.evaluate
            seen = []

            def pause_once(instance, case, expected):
                record = evaluate(instance, case, expected)
                seen.append((case['name'], case['steps'], case['ratio']))
                if len(seen) == 1:
                    (out / 'PAUSE').touch()
                return record

            with patch.object(Evaluation, 'evaluate', pause_once):
                self.assertEqual(main(args), 0)
                progress = json.loads((out / 'progress.json').read_text())
                self.assertEqual((progress['status'], progress['completed']), ('PAUSED', 1))
                self.assertFalse((out / 'summary.json').exists())
                (out / 'PAUSE').unlink()
                self.assertEqual(main(['--resume', '--output', str(out)]), 0)
            self.assertEqual((len(seen), len(set(seen))), (12, 12))
            result = json.loads((out / 'summary.json').read_text())
            self.assertIs(result['reserved_test_evaluated'], False)
            self.assertEqual(result['status'], 'COMPLETED_DEVELOPMENT')
            self.assertEqual(result['replay_mae_warnings'], [])
            self.assertEqual(json.loads((out / 'progress.json').read_text())['status'], 'COMPLETED')
            expected = {(model, steps, ratio) for ratio in (.25, .4, .6)
                        for model, steps in (('cnn', 1), ('nca', 4), ('nca', 8), ('nca', 16))}
            rows = result['comparisons']
            self.assertEqual({(r['model'], r['steps'], r['ratio']) for r in rows}, expected)
            self.assertTrue(all(r['n'] == 2 and r['seeds'] == 1 for r in rows))
            with (out / 'summary.csv').open(newline='') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), len(expected))
            self.assertGreater((out / 'index.html').stat().st_size, 0)
            with patch.object(ConvRestorer, 'forward', side_effect=AssertionError('Unexpected CNN replay')), \
                    patch.object(GridRestorer, 'forward', side_effect=AssertionError('Unexpected NCA replay')):
                self.assertEqual(main(args + ['--resume']), 0)
            with (queue / 'nca-steps8-s17/best.pt').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(ValueError):
                main(args + ['--resume'])
