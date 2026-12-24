import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

from pictoglyphml.provenance.capture import verify_capture
from pictoglyphml.provenance.files import encode, sha256
from pictoglyphml.provenance.launch import add_launch, run_command


_CHILD = """import sys
from pathlib import Path

directory, output, source = map(Path, sys.argv[1:4])
mode = sys.argv[4]
assert (directory / 'provenance' / 'start.json').is_file()
assert not (directory / 'provenance' / 'finish.json').exists()
assert sys.argv[5] == 'private; argument'
output.mkdir(exist_ok=True)
(output / 'run.json').write_text('{"reserved_test_evaluated":false,"private":"source-locations"}')
if mode == 'fail':
    sys.exit(19)
if mode == 'pause':
    (output / 'progress.json').write_text('{"status":"PAUSED"}')
    sys.exit(0)
if mode == 'skip':
    sys.exit(0)
if mode == 'edit':
    source.write_text('changed')
if mode == 'protected':
    (output / 'summary.json').write_text('{"partition":"test"}')
    sys.exit(0)
if mode == 'incomplete':
    (output / 'summary.json').write_text('{"comparisons":[],"evaluation_count":1}')
    sys.exit(0)
(output / 'summary.json').write_text('{"partition":"validation","private":"raw-results"}')
(output / 'progress.json').write_text('{"status":"COMPLETED"}')
"""


class LaunchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'input.csv'
        self.source.write_bytes(b'private-rows')
        self.code = self.root / 'synthetic runner.py'
        self.code.write_text(_CHILD, encoding='utf-8')
        self.config = self.root / 'config.json'
        self.config.write_bytes(encode({'token': 'secret-value'}))
        self.output = self.root / 'experiment'
        self.attempt = self.root / 'attempt'
        self.parser = argparse.ArgumentParser()
        add_launch(self.parser.add_subparsers(dest='command'))

    def _run(self, mode, *extra):
        args = ['run', '--capture', str(self.attempt), '--output', str(self.output),
                '--input', f'release={self.source}', '--code', str(self.code), '--config', str(self.config),
                '--seed', '17', '--seed', '42', *extra, '--', sys.executable, '-B', str(self.code),
                str(self.attempt), str(self.output), str(self.source), mode, 'private; argument']
        return run_command(self.parser.parse_args(args))

    def _receipt(self, stage='finish'):
        return json.loads((self.attempt / 'provenance' / (stage + '.json')).read_bytes())

    def test_fingerprints_before_launch_and_no_private_values(self):
        policy = self.root / 'policy.json'
        criteria = [{'metric': 'mrr', 'direction': 'MAXIMISE', 'threshold': 0.5}]
        policy.write_bytes(encode(criteria))
        self.assertEqual(self._run('ok', '--criteria', str(policy)), 0)
        start, finish = self._receipt('start'), self._receipt()
        self.assertEqual(start['selection'], {'kind': 'declared', 'criteria': criteria})
        self.assertEqual(start['seeds'], [17, 42])
        self.assertEqual(start['inputs']['release'], sha256(self.source.read_bytes()))
        self.assertEqual(start['inputs']['configuration'], sha256(self.config.read_bytes()))
        self.assertEqual(start['implementation']['runner'], sha256(self.code.read_bytes()))
        self.assertEqual(finish['status'], 'COMPLETED')
        for name in ('summary', 'progress', 'run'):
            self.assertEqual(finish['results'][name + '_sha256'], sha256((self.output / (name + '.json')).read_bytes()))
        self.assertTrue((self.attempt / '.gitignore').exists())
        for value in (self.root.name, 'private; argument', 'secret-value', 'raw-results', 'private-rows', 'source-locations'):
            self.assertNotIn(value, str((start, finish)))

    def test_child_failure_propagates_exact_code(self):
        self.assertEqual(self._run('fail'), 19)
        self.assertEqual(self._receipt()['status'], 'FAILED')
        self.assertEqual(self._receipt()['results'], {'exit_code': 19})

    def test_external_verification_requires_original_results(self):
        self.assertEqual(self._run('ok'), 0)
        with self.assertRaises(ValueError):
            verify_capture(self.attempt)
        start, finish = verify_capture(self.attempt, self.output)
        self.assertEqual(start['experiment'], 'external')
        self.assertEqual(finish['status'], 'COMPLETED')
        (self.output / 'summary.json').write_bytes(encode({'partition': 'validation'}))
        with self.assertRaises(ValueError):
            verify_capture(self.attempt, self.output)

    def test_pause_then_resume_requires_a_new_attempt(self):
        self.assertEqual(self._run('pause'), 0)
        self.assertEqual(self._receipt()['status'], 'PAUSED')
        with self.assertRaises(FileExistsError):
            self._run('ok', '--resume')
        self.attempt = self.root / 'retry'
        self.assertEqual(self._run('ok', '--resume'), 0)
        self.assertEqual(self._receipt()['status'], 'COMPLETED')
        self.assertEqual(self._receipt('start')['selection'], {'kind': 'unspecified'})

    def test_unchanged_summary_cannot_be_reused(self):
        self.output.mkdir()
        summary = self.output / 'summary.json'
        original = encode({'partition': 'validation'})
        summary.write_bytes(original)
        with self.assertRaises(ValueError):
            self._run('skip')
        with self.assertRaises(ValueError):
            self._run('skip', '--resume')
        self.assertEqual(self._receipt()['status'], 'FAILED')
        self.assertEqual(summary.read_bytes(), original)

    def test_protected_missing_and_changed_evidence_fail_closed(self):
        for mode in ('protected', 'skip', 'incomplete', 'edit'):
            with self.subTest(mode=mode):
                self.attempt = self.root / ('capture-' + mode)
                self.output = self.root / ('output-' + mode)
                with self.assertRaises(ValueError):
                    self._run(mode)
                self.assertEqual(self._receipt()['status'], 'FAILED')

    def test_invalid_declarations_do_not_launch(self):
        for option in [('release', self.source), ('../bad', self.source), ('configuration', self.config)]:
            with self.assertRaises(ValueError):
                self._run('ok', '--input', f'{option[0]}={option[1]}')
        with self.assertRaises(ValueError):
            self._run('ok', '--criteria', str(self.config))
        self.attempt = self.output / 'receipt'
        with self.assertRaises(ValueError):
            self._run('ok')
        self.assertFalse(self.output.exists())
