"""Check resource reservations and concurrent queue execution."""
import tempfile
import time
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from pictoglyphml.experiments import experiment_worker as worker
from pictoglyphml.experiments.experiment_queue import ExperimentQueue
from pictoglyphml.experiments.experiment_scheduler import ResourceBudget


class ParallelTests(unittest.TestCase):
    def test_budget(self):
        budget = ResourceBudget(4, 2, 4096)
        self.assertTrue(budget.fits('feature-analysis', ['dataset-profile']))
        self.assertFalse(budget.fits('feature-analysis', ['feature-clustering']))
        self.assertFalse(budget.fits('smoke', ['smoke', 'smoke']))

    def test_changed_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = ExperimentQueue(tmp)
            first, second = queue.submit('smoke'), queue.submit('smoke')
            queue.cancel(first['id'])
            self.assertIsNone(queue.claim(first['id']))
            self.assertEqual(queue.claim(second['id'])['id'], second['id'])

    def test_parallel_and_unique(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = ExperimentQueue(tmp)
            for _ in range(4):
                queue.submit('smoke')
            with patch.object(worker, 'build_command', return_value=[sys.executable, '-c', 'import time; time.sleep(.5)']):
                worker.run(queue, workers=2, cpu_budget=2)
            rows = queue.list()
            self.assertTrue(all(r['status'] == 'SUCCEEDED' for r in rows))
            self.assertLess(rows[1]['started_at'], rows[0]['finished_at'])
            self.assertGreaterEqual(rows[2]['started_at'], min(r['finished_at'] for r in rows[:2]))
            self.assertEqual(len({r['directory'] for r in rows}), 4)
            self.assertTrue(all((Path(r['directory'])/'resource_usage.csv').is_file() for r in rows))

    def test_oversized_stays_queued(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = ExperimentQueue(tmp)
            job = queue.submit('smoke')
            with self.assertRaises(ValueError):
                worker.run(queue, ram_budget_gb=.01)
            self.assertEqual(queue.get(job['id'])['status'], 'QUEUED')
