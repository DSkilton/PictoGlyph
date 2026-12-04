import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pictoglyphml.monitoring.callbacks import CSVLogger, ResourceMonitor, TensorBoard
from pictoglyphml.monitoring.experiment import Experiment, completed_runs, rank_runs, canonical_hash
from pictoglyphml.monitoring.training import TrainingCallbacks
from pictoglyphml.monitoring.run_registry import sweep_configurations
from pictoglyphml.experiments import mmm_retrieval_benchmark as mmm


class FakeWriter:
    def __init__(self, **kwargs):
        self.values = []
        self.closed = False
        self.graphs = 0
        self.histograms = 0

    def add_scalar(self, *args):
        self.values.append(args)

    def add_graph(self, *args):
        self.graphs += 1

    def add_histogram(self, *args):
        self.histograms += 1

    def close(self):
        self.closed = True


class MonitoringTests(unittest.TestCase):
    def test_runs_and_ranking(self):
        with tempfile.TemporaryDirectory() as tmp:
            tb = TensorBoard(FakeWriter)
            with Experiment(tmp, 'test', {'seed': 17}, [CSVLogger(), tb, ResourceMonitor()]) as run:
                run.event('batch', scalars={'count': 4})
                run.record_result('validation', 'rgb', {'mrr': .6}, 'same')
                run.record_result('test', 'rgb', {'mrr': .99}, 'same')
            self.assertTrue(tb.writer.closed)
            self.assertIn(('count', 4, 2), tb.writer.values)
            self.assertTrue((run.directory / 'history.csv').exists())
            self.assertTrue((run.directory / 'resource_metrics.csv').exists())
            self.assertEqual(rank_runs(tmp, 'mrr', 'same')[0]['score'], .6)
            with Experiment(tmp, 'test', {'seed': 17}) as again:
                self.assertNotEqual(again.run_id, run.run_id)
                self.assertEqual(again.fingerprint, run.fingerprint)
            self.assertEqual(len(list(completed_runs(tmp))), 2)

    def test_failure_and_interrupt_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            for exc, expected in [(ValueError('bad'), 'FAILED'), (KeyboardInterrupt(), 'INTERRUPTED')]:
                with self.assertRaises(type(exc)):
                    with Experiment(tmp, 'test', {}) as run:
                        raise exc
                self.assertEqual(json.loads((run.directory / 'run.json').read_text())['state'], expected)
            self.assertEqual(list(completed_runs(tmp)), [])

    def test_checkpoint_restore_and_resume(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
            tb = TensorBoard(FakeWriter)
            with Experiment(tmp, 'train', {'model': 'linear', 'seed': 17}, [tb]) as run:
                training = TrainingCallbacks(run, model, optimizer, patience=2)
                training.model_graph(torch.ones(1, 2))
                optimizer.zero_grad()
                loss = model(torch.ones(1, 2)).square().mean()
                training.check_loss(loss)
                loss.backward()
                optimizer.step()
                self.assertFalse(training.on_epoch_end(1, {'val_loss': .2, 'loss': float(loss.detach())}))
                best = model.weight.detach().clone()
                with torch.no_grad():
                    model.weight.add_(1)
                self.assertFalse(training.on_epoch_end(2, {'val_loss': .3}))
                self.assertTrue(training.on_epoch_end(3, {'val_loss': .4}))
                latest = run.directory / 'latest.pt'
                self.assertTrue((run.directory / 'best.pt').exists())
                training.restore_best()
                torch.testing.assert_close(model.weight, best)
                with self.assertRaises(FloatingPointError):
                    training.check_loss(float('nan'))
            self.assertEqual(tb.writer.graphs, 1)
            self.assertGreater(tb.writer.histograms, 0)
            with Experiment(tmp, 'train', {'model': 'linear', 'seed': 17}, parent_run=run.run_id) as resumed:
                other = torch.nn.Linear(2, 1)
                opt = torch.optim.AdamW(other.parameters(), lr=.01)
                callbacks = TrainingCallbacks(resumed, other, opt, patience=2)
                with self.assertRaises(ValueError):
                    callbacks.resume(latest)
                epoch, _ = callbacks.resume(latest, trusted=True)
                self.assertEqual(epoch, 4)
                self.assertEqual(callbacks.best_epoch, 1)
                callbacks.restore_best()
                torch.testing.assert_close(other.weight, best)

    def test_sweep_names(self):
        rows = list(sweep_configurations({'lr': [.01, .02], 'loss': ['ce']}, [17, 42]))
        self.assertEqual(len(rows), 4)
        self.assertEqual(len({x[0] for x in rows}), 4)

    def test_synthetic_retrieval_integration(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.mkdir()
            output = root / 'out'
            rows = []
            for i in range(12):
                path = source / f'{i}.png'
                Image.new('RGB', (12, 12), (i, i, i)).save(path)
                rows.append({'relative_path': path.name, 'source_document': str(i), 'style': 'STN', 'gardiner_label': 'A1' if i % 2 else 'B1', 'sha256': mmm.sha256(path)})
            manifest = root / 'manifest.csv'
            mmm.write_csv(manifest, rows, list(rows[0]))
            active = mmm.plan(manifest, output, 17)
            profile = {'split_sha256': mmm.sha256(output / 'split.csv')}
            import hashlib
            key = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
            mmm.write_json(output / 'embedding_profile.json', {**profile, 'profile_sha256': key})
            with mmm.open_cache(output) as conn:
                for row in active:
                    for v in mmm.VARIANTS:
                        vector = np.array([1, 0] if row['gardiner_label'] == 'A1' else [0, 1], dtype='<f4')
                        conn.execute('INSERT INTO vectors VALUES (?,?,?,?,?)', (key, row['sha256'], v, 2, vector.tobytes()))
            with Experiment(output / 'runs', 'evaluate', {}, [CSVLogger()]) as run:
                mmm.evaluate(active, source, output, 'validation', run)
            self.assertTrue((run.directory / 'evaluation-validation' / 'rgb_confusion_matrix.png').exists())
            self.assertEqual(len(run.results), 3)
            self.assertTrue((run.directory / 'evaluation-validation' / 'shape_failures.csv').exists())
            self.assertEqual(json.loads((run.directory / 'run.json').read_text())['state'], 'COMPLETED')

    def test_output_lock(self):
        from pictoglyphml.monitoring.experiment import output_lock
        with tempfile.TemporaryDirectory() as tmp:
            with output_lock(tmp):
                with self.assertRaises(RuntimeError):
                    with output_lock(tmp):
                        pass
            with output_lock(tmp):
                pass
            self.assertFalse((Path(tmp) / '.benchmark.lock').exists())

    def test_scheduler_and_best_checkpoint(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            model = torch.nn.Linear(1, 1)
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=0, factor=.5)
            with Experiment(tmp, 'train', {'model': 'linear', 'scheduler': 'plateau'}) as run:
                cb = TrainingCallbacks(run, model, optimizer, patience=1, scheduler=scheduler)
                self.assertFalse(cb.on_epoch_end(1, {'val_loss': 1.0}))
                expected = model.weight.detach().clone()
                with torch.no_grad():
                    model.weight.add_(2)
                self.assertTrue(cb.on_epoch_end(2, {'val_loss': 2.0}))
                self.assertAlmostEqual(optimizer.param_groups[0]['lr'], .05)
                torch.testing.assert_close(model.weight, expected)
                latest = torch.load(run.directory / 'latest.pt', weights_only=False)
                self.assertEqual(latest['epoch'], 2)
                self.assertEqual(latest['best_epoch'], 1)
                self.assertEqual(torch.load(run.directory / 'best.pt', weights_only=False)['epoch'], 1)
