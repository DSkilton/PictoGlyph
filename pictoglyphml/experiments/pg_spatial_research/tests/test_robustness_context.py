import json
import tempfile
import unittest
from pathlib import Path

from pictoglyphml.experiments.pg_spatial_research.robustness.context import audit


class ContextAuditTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.date = dict(id='ctx-00001', family='chronology', priority=4, band=100)
        self.graph = dict(id='ctx-00002', family='metadata_graph', priority=8, field='label', control='real', weight=0.)
        self.plan = self.root / 'plan.json'
        self.write(self.plan, jobs=[self.date, self.graph], config={'manifest': 'private'})

    @staticmethod
    def write(path, **data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'reserved_test_evaluated': False, **data}))

    def test_read_only_diagnostics(self):
        reason = 'Fewer than four held-out artefacts with reviewed production-date intervals'
        self.write(self.root / self.date['id'] / 'status.json', job=self.date, status='BLOCKED_DATA', reason=reason)
        metrics = {'metadata_edge_retrieval': {'top1': .75, 'rr': .86}, 'unrelated': {'top1': .9}}
        self.write(self.root / self.graph['id'] / 'status.json', job=self.graph, status='COMPLETE',
                   results={'metrics': metrics, 'diagnostics': {'text': 'private'}})
        before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        output = audit(self.root)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        self.assertNotIn('private', json.dumps(output))
        self.assertEqual(output['status'], 'AUDITED')
        self.assertEqual(output['counts'], {'P4:BLOCKED_DATA': 1, 'P8:COMPLETE': 1})
        self.assertEqual(output['summary'], {'complete': {'metadata_graph/label': 1}, 'blocked': {'chronology': 1}})
        blocked, complete = output['rows']
        self.assertEqual((blocked['reason'], blocked['top1'], blocked['band']), (reason, None, 100))
        self.assertEqual((complete['top1'], complete['rr'], complete['field']), (.75, .86, 'label'))

    def test_absent_partial_or_failed(self):
        for path in (None, self.root / 'missing'):
            self.assertEqual(audit(path)['status'], 'NOT_AVAILABLE')
        self.write(self.root / self.date['id'] / 'status.json', job=self.date, status='FAILED', reason='private')
        output = audit(self.root)
        self.assertEqual(output['counts'], {'P4:FAILED': 1, 'P8:NOT_STARTED': 1})
        self.assertNotIn('private', json.dumps(output))

    def test_reject_mismatches_unsafe_paths_and_reserved_data(self):
        path = self.root / self.date['id'] / 'status.json'
        for job, flag in [(self.date, True), (self.graph, False)]:
            self.write(path, job=job, status='COMPLETE', reserved_test_evaluated=flag)
            with self.assertRaises(ValueError):
                audit(self.root)
        path.unlink()
        for jobs, flag in [([self.date], True), ([self.date, self.date], False), ([dict(self.date, id='../x')], False)]:
            self.write(self.plan, jobs=jobs, reserved_test_evaluated=flag)
            with self.assertRaises(ValueError):
                audit(self.root)
        self.write(self.plan, jobs=[self.date])
        path.symlink_to(self.plan)
        with self.assertRaises(ValueError):
            audit(self.root)
        path.unlink()
        path.parent.rmdir()
        path.parent.symlink_to(self.root)
        with self.assertRaises(ValueError):
            audit(self.root)
