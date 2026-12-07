"""Check read-only reporting and deterministic CPU work."""
import tempfile
import unittest
from pathlib import Path
from pictoglyphml.experiments import experiment_performance as p
from pictoglyphml.experiments.experiment_queue import ExperimentQueue


class PerformanceTests(unittest.TestCase):
    def test_benchmark(self):
        rows = p.benchmark(2, 100, (1,2))
        self.assertEqual([r['workers'] for r in rows], [1,2])
        self.assertTrue(all(r['seconds'] > 0 for r in rows))

    def test_readonly_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)/'queue'
            q = ExperimentQueue(state)
            job = q.submit('smoke')
            q.claim()
            q.finish(job['id'], 'SUCCEEDED', 0)
            before = q.database.read_bytes()
            out = Path(tmp)/'report'
            summary = p.run(state, out)
            self.assertEqual(summary['completed_jobs'],1)
            self.assertEqual(q.database.read_bytes(), before)
            self.assertTrue((out/'job_timeline.svg').is_file())
            with self.assertRaises(ValueError):
                p.run(state,out)
