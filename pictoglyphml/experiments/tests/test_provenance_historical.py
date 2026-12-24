import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from pictoglyphml.provenance.__main__ import main
from pictoglyphml.provenance.example import create_run
from pictoglyphml.provenance.files import encode
from pictoglyphml.provenance.historical import audit_history
from pictoglyphml.provenance.observations import SCORES


def _snapshot(path):
    return {p.relative_to(path): p.read_bytes() for p in path.rglob('*') if p.is_file()}


def _scores(value):
    return dict.fromkeys(SCORES, value)


def _stats(spread='std', mean=0.5, sd=0.5):
    return {key: {'mean': mean, spread: sd} for key in SCORES}


class HistoricalAuditTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.archive = self.base / 'archive'
        self.run = self.archive / 'example'
        create_run(self.run)

    def _write(self, name, value):
        (self.run / name).write_bytes(encode(value))

    def _record(self):
        return audit_history([self.run])['records'][0]

    def test_stdout_and_private_bundle_agree_and_inputs_are_unchanged(self):
        snapshot = _snapshot(self.archive)
        stream = io.StringIO()
        with redirect_stdout(stream):
            main(['audit', str(self.archive)])
        report = json.loads(stream.getvalue())
        self.assertEqual(snapshot, _snapshot(self.archive))
        self.assertEqual(report['totals']['decisions_created'], 0)
        self.assertEqual(report['totals']['statuses'], {'verified': 1})
        self.assertEqual(report['records'][0]['kind'], 'observation')
        self.assertNotIn(str(self.base), stream.getvalue())
        self.assertNotIn('observation_id', stream.getvalue())
        output = self.base / 'private'
        self.assertEqual(audit_history([self.run], output=output), report)
        self.assertEqual((output / 'audit.json').read_bytes(), encode(report))
        self.assertEqual(set(_snapshot(output)), {Path('audit.json'), Path('.gitignore')})
        self.assertEqual(snapshot, _snapshot(self.archive))
        with self.assertRaises(FileExistsError):
            audit_history([self.run], output=output)

    def test_input_overlap_empty_roots_and_output_inside_archive_are_rejected(self):
        empty = self.base / 'empty'
        empty.mkdir()
        for roots in ([], [empty], [self.archive, self.run], [self.run, self.run]):
            with self.assertRaises(ValueError):
                audit_history(roots)
        with self.assertRaises(ValueError):
            audit_history([self.archive], output=self.run / 'report')
        self.assertFalse((self.run / 'report').exists())

    def test_mirrors_are_checked_independently_and_conflicts_excluded(self):
        mirror = self.base / 'mirror'
        shutil.copytree(self.archive, mirror)
        roots = [self.archive, mirror]
        totals = audit_history(roots)['totals']
        self.assertEqual((totals['summary_files_seen'], totals['distinct_paths'], totals['matching_copies']), (2, 1, 1))
        self.assertEqual(totals['metrics_checked'], 20)
        path = mirror / 'example' / 'seed-17' / 'comparison.json'
        path.write_bytes(path.read_bytes() + b'\n')
        totals = audit_history(roots)['totals']
        self.assertEqual(totals['statuses'], {'conflict': 1})
        self.assertEqual(totals['metrics_checked'], 0)
        path.unlink()
        self.assertEqual(audit_history(roots)['totals']['statuses'], {'conflict': 1})

    def test_unknown_and_protected_summaries_do_not_trigger_scoring(self):
        for flags in ({'partition': 'test'}, {'status': 'FROZEN_RESERVED'}, {'test_vectors_loaded': True},
                      {'reserved_test_evaluated': True}, {'test_evaluated': 'false'}):
            self._write('summary.json', {'classifier_per_seed': [], **flags})
            self.assertEqual(self._record()['status'], 'protected')
        self._write('summary.json', {'experiment': 'unrelated'})
        self.assertEqual(self._record()['status'], 'unassessed')
        self._write('evaluation_manifest.json', {})
        self.assertEqual(self._record()['status'], 'protected')

    def test_broken_summary_does_not_hide_other_runs(self):
        (self.run / 'summary.json').write_bytes(b'{"a":0,"a":1}')
        create_run(self.archive / 'another')
        totals = audit_history([self.archive])['totals']
        self.assertEqual(totals['statuses'], {'unreadable': 1, 'verified': 1})

    def test_legacy_validation_statistics_and_duplicate_seeds(self):
        (self.run / 'vector_index.json').unlink()
        self._write('configuration.json', {'seeds': [1, 2, 3]})
        summary = {'partition': 'validation', 'per_seed': [{'arm_a': _scores(n)} for n in (0, .5, 1)],
                   'aggregate': {'arm_a': _stats()}}
        self._write('summary.json', summary)
        self.assertEqual(self._record()['metrics_checked'], 5)
        self._write('configuration.json', {'seeds': [1, 2, 2]})
        self.assertEqual(self._record()['status'], 'mismatch')
        self._write('configuration.json', {'seeds': [1, 2, 3]})
        summary['aggregate']['arm_a']['mrr']['mean'] = 0.75
        self._write('summary.json', summary)
        self.assertEqual(self._record()['status'], 'mismatch')

    def test_pilot_uses_population_deviation(self):
        arms = ['raw_image_control', 'learned_image_control']
        self._write('configuration.json', {'seeds': [1, 2], 'evaluation': 'validation only'})
        self._write('summary.json', {arm: _stats('sd') for arm in arms})
        self._write('results.json', {str(i + 1): {arm: _scores(i) for arm in arms} for i in range(2)})
        self.assertEqual(self._record()['metrics_checked'], 10)

    def test_relationship_requires_every_arm_for_every_seed(self):
        self._write('configuration.json', {'seeds': [1, 2, 3]})
        rows = [dict(arm='visual', seed=i + 1, retrieval=_scores(i / 2)) for i in range(3)]
        aggregate = {'visual': {'retrieval.' + k: v for k, v in _stats('sd').items()}}
        summary = dict(status='DEVELOPMENT_ONLY', aggregate=aggregate, per_seed=rows)
        self._write('summary.json', summary)
        self.assertEqual(self._record()['metrics_checked'], 5)
        rows.pop()
        self._write('summary.json', summary)
        self.assertEqual(self._record()['status'], 'mismatch')
