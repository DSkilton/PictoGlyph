import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.experiments import experiment_queue as jobs
from pictoglyphml.experiments import experiment_worker as worker


class ExperimentQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.state = Path(self.temp.name) / 'state'
        self.queue = jobs.ExperimentQueue(self.state)

    def test_persistent_fifo(self):
        first = self.queue.submit('smoke')
        second = self.queue.submit('smoke')
        reopened = jobs.ExperimentQueue(self.state)
        self.assertEqual(reopened.claim()['id'], first['id'])
        self.assertEqual(reopened.claim()['id'], second['id'])
        self.assertIsNone(reopened.claim())

    def test_cancel_only_queued(self):
        first = self.queue.submit('smoke')
        second = self.queue.submit('smoke')
        self.queue.cancel(first['id'])
        self.assertEqual(self.queue.get(first['id'])['status'], 'CANCELLED')
        self.assertEqual(self.queue.claim()['id'], second['id'])
        with self.assertRaises(ValueError):
            self.queue.cancel(second['id'])

    def test_unknown_job_and_arguments(self):
        with self.assertRaises(ValueError):
            self.queue.submit('arbitrary-shell-command')
        with self.assertRaises(ValueError):
            self.queue.submit('smoke', {'input': '/tmp'})
        with self.assertRaises(ValueError):
            self.queue.get('missing')
        self.assertEqual(self.queue.list(), [])

    def test_success_and_log(self):
        first = self.queue.submit('smoke')
        second = self.queue.submit('smoke')
        worker.run(self.queue)
        for entry in (first, second):
            job = self.queue.get(entry['id'])
            self.assertEqual(job['status'], 'SUCCEEDED')
            self.assertEqual(job['exit_code'], 0)
            self.assertIn('smoke test passed', (Path(job['directory']) / 'run.log').read_text())
            manifest = json.loads((Path(job['directory']) / 'job.json').read_text())
            self.assertEqual(manifest['id'], job['id'])
            self.assertEqual(manifest['spec']['code_hashes'], job['spec']['code_hashes'])
            self.assertIsNotNone(job['started_at'])
            self.assertIsNotNone(job['finished_at'])

    def test_once(self):
        first = self.queue.submit('smoke')
        second = self.queue.submit('smoke')
        worker.run(self.queue, once=True)
        self.assertEqual(self.queue.get(first['id'])['status'], 'SUCCEEDED')
        self.assertEqual(self.queue.get(second['id'])['status'], 'QUEUED')

    def test_single_worker_lock(self):
        with worker.worker_lock(self.state):
            with self.assertRaises(RuntimeError):
                worker.run(self.queue)
        with worker.worker_lock(self.state):
            pass

    def test_recover_without_retry(self):
        first = self.queue.submit('smoke')
        second = self.queue.submit('smoke')
        self.queue.claim()
        worker.run(self.queue)
        self.assertEqual(self.queue.get(first['id'])['status'], 'INTERRUPTED')
        self.assertEqual(self.queue.get(second['id'])['status'], 'SUCCEEDED')

    def test_nonzero_exit_and_next_job(self):
        first = self.queue.submit('smoke')
        second = self.queue.submit('smoke')
        real = worker.build_command
        with patch.object(worker, 'build_command', side_effect=lambda job: [sys.executable, '-c', 'raise SystemExit(7)'] if job['id'] == first['id'] else real(job)):
            worker.run(self.queue)
        self.assertEqual(self.queue.get(first['id'])['exit_code'], 7)
        self.assertEqual(self.queue.get(first['id'])['status'], 'FAILED')
        self.assertEqual(self.queue.get(second['id'])['status'], 'SUCCEEDED')

    def test_code_change_blocks_execution(self):
        job = self.queue.submit('smoke')
        with patch.object(worker, 'code_hashes', return_value={'changed': 'hash'}), patch.object(worker.subprocess, 'Popen') as popen:
            worker.run(self.queue)
            popen.assert_not_called()
        result = self.queue.get(job['id'])
        self.assertEqual(result['status'], 'FAILED')
        self.assertIn('code changed', result['error'])

    def test_input_summary_change_blocks_execution(self):
        source = Path(self.temp.name) / 'source'
        source.mkdir()
        summary = source / 'summary.json'
        summary.write_text('{}')
        job = self.queue.submit('curriculum-difficulty', {'input': source})
        summary.write_text('{"changed": true}')
        with patch.object(worker.subprocess, 'Popen') as popen:
            worker.run(self.queue)
            popen.assert_not_called()
        self.assertIn('Input summary changed', self.queue.get(job['id'])['error'])

    def test_registered_output_is_unique(self):
        source = Path(self.temp.name) / 'source'
        source.mkdir()
        (source / 'summary.json').write_text('{}')
        first = self.queue.submit('dataset-partitioning', {'spatial': source, 'curriculum': source})
        second = self.queue.submit('dataset-partitioning', {'spatial': source, 'curriculum': source})
        self.assertNotEqual(jobs.build_command(first)[-1], jobs.build_command(second)[-1])
        self.assertEqual(jobs.build_command(first)[-1], str(Path(first['directory']) / 'results'))
        self.assertEqual(jobs.build_command(first)[4], 'pictoglyphml.experiments.dataset_partitioning')

    def test_existing_job_directory_preserved(self):
        job = self.queue.submit('smoke')
        directory = Path(job['directory'])
        directory.mkdir(parents=True)
        (directory / 'run.log').write_text('existing')
        worker.run(self.queue)
        self.assertEqual(self.queue.get(job['id'])['status'], 'FAILED')
        self.assertEqual((directory / 'run.log').read_text(), 'existing')

    def test_missing_summary_rejected(self):
        source = Path(self.temp.name) / 'empty'
        source.mkdir()
        with self.assertRaises(FileNotFoundError):
            self.queue.submit('curriculum-difficulty', {'input': source})
        self.assertEqual(self.queue.list(), [])

    def test_cli_submit_and_worker(self):
        args = [sys.executable, '-B', '-m']
        output = subprocess.check_output(args + [jobs.MODULE_PREFIX + 'experiment_queue', '--state', str(self.state), 'submit', 'smoke'], text=True)
        job = json.loads(output)
        subprocess.run(args + [jobs.MODULE_PREFIX + 'experiment_worker', '--state', str(self.state), '--once'], check=True, capture_output=True)
        self.assertEqual(self.queue.get(job['id'])['status'], 'SUCCEEDED')


if __name__ == '__main__':
    unittest.main()
