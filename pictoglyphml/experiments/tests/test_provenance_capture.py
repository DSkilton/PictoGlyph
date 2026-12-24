import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from pictoglyphml.provenance.__main__ import example_policy, main, prepare
from pictoglyphml.provenance.capture import capture, verify_capture
from pictoglyphml.provenance.decision import build_decision
from pictoglyphml.provenance.development import context_ablation, fusion, observations
from pictoglyphml.provenance.example import create_run
from pictoglyphml.provenance.files import encode, read, sha256
from pictoglyphml.provenance.historical import audit_history
from pictoglyphml.provenance.observations import load_comparison


class CaptureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.directory = self.base / 'experiment'
        self.directory.mkdir()
        self.folder = self.directory / 'provenance'
        self.source = self.directory / 'configuration.json'
        self.result = self.directory / 'summary.json'
        self.source.write_bytes(encode({'private': '/personal/data'}))

    def _attempt(self, **changes):
        settings = dict(experiment='test', inputs={'split': 'a' * 64}, implementation={'runner': 'b' * 64},
                        seeds=[17, 42], parameters={'epochs': 1}, selection={'kind': 'none'}, bound_files=[self.source.name])
        return capture(self.directory, **{**settings, **changes})

    def _run(self):
        with self._attempt() as attempt:
            self.assertTrue((self.folder / 'start.json').is_file())
            self.assertFalse((self.folder / 'finish.json').exists())
            self.result.write_bytes(encode({'status': 'DEVELOPMENT_ONLY'}))
            attempt.complete(results={'top_1': 0.75}, files=['summary.json'])

    def test_pre_run_identity_and_no_overwrite(self):
        self._run()
        start, finish = verify_capture(self.directory)
        self.assertEqual(start['seeds'], [17, 42])
        self.assertEqual(start['bound_files']['configuration.json'], sha256(self.source.read_bytes()))
        self.assertEqual(finish['artifacts']['summary.json'], sha256(self.result.read_bytes()))
        self.assertEqual(finish['status'], 'COMPLETED')
        self.assertNotIn('personal', str(start) + str(finish))
        with self.assertRaises(FileExistsError):
            self._run()
        with redirect_stdout(io.StringIO()) as out:
            main(['verify', str(self.directory)])
        self.assertEqual(json.loads(out.getvalue())['run_id'], start['run_id'])

    def test_failure_and_interrupt_do_not_disclose_exceptions(self):
        for status, error in [('FAILED', RuntimeError), ('INTERRUPTED', KeyboardInterrupt)]:
            self.directory = self.base / status
            self.directory.mkdir()
            with self.assertRaises(error), self._attempt(bound_files=[]) as run:
                run.complete(results={}, files=[])
                raise error('private-name')
            _, finish = verify_capture(self.directory)
            self.assertEqual(finish['status'], status)
            self.assertNotIn('private-name', str(finish))

    def test_plan_summary_and_outcome_edits_are_detected(self):
        self._run()
        for path in [self.source, self.result, self.folder / 'start.json', self.folder / 'finish.json']:
            original = path.read_bytes()
            path.write_bytes(encode({**json.loads(original), 'modified': True}))
            with self.assertRaises(ValueError):
                verify_capture(self.directory)
            path.write_bytes(original)
        (self.folder / 'finish.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            verify_capture(self.directory)

    def test_changed_bound_file_cannot_finish_successfully(self):
        with self.assertRaises(ValueError), self._attempt() as run:
            self.source.write_bytes(b'{}')
            run.complete(results={}, files=['configuration.json'])
        self.assertEqual(read(self.folder / 'finish.json')[0]['status'], 'FAILED')

    def test_invalid_metadata_and_path_escape(self):
        for changes in (dict(seeds=[1, 1]), dict(seeds=[True]), dict(inputs={'manifest': 'unknown'}),
                        dict(parameters={'path': '/private/data'}), dict(bound_files=['../other'])):
            with self.assertRaises(ValueError), self._attempt(**changes):
                self.fail('Invalid inputs were accepted')
        with self.assertRaises(ValueError), self._attempt() as run:
            run.complete(results={}, files=['../other'])
        self.assertEqual(verify_capture(self.directory)[1]['status'], 'FAILED')

    def test_fixed_fusion_records_ineffective_shuffle(self):
        self.source.write_bytes(encode(dict(seeds=[17], implementation_sha256='a'*64, distinct_present_metadata_reference=1)))
        (self.directory / 'vector_index.json').write_bytes(b'[]')
        (self.directory / 'input_vectors.npz').write_bytes(b'fixture')
        with fusion(self.directory, ['private_label'], ['private_group']):
            folder = self.directory / 'seed-17' / 'shuffled_context'
            folder.mkdir(parents=True)
            (folder / 'training.json').write_bytes(encode(dict(changed_context_rows=0)))
            self.result.write_bytes(encode({'aggregate': {'shuffled_context': {'mrr': {'mean': 0.5}}}}))
        plan, finish = verify_capture(self.directory)
        self.assertEqual(plan['selection']['kind'], 'fixed_final_epoch')
        self.assertTrue(finish['results']['ineffective_shuffle'])
        self.assertNotIn('private_', str(plan))

    def test_context_ablation_binds_protocol_and_best_checkpoint_even_on_fixed_budget(self):
        code = {'pg_context_ablation.py': 'a'*64, 'pg_research_common.py': 'b'*64}
        config = dict(arguments={'seeds': [42], 'fixed_budget': True}, data={'split_sha256': 'c'*64}, implementation_sha256=code)
        self.source.write_bytes(encode(config))
        (self.directory / 'protocol.json').write_bytes(b'{}')
        with context_ablation(self.directory, 'd'*64):
            folder = self.directory / 'seed-42' / 'shuffled_context'
            folder.mkdir(parents=True)
            (folder / 'result.json').write_bytes(encode(dict(shuffle_changed_reference_fraction=0.8, shuffle_changed_validation_fraction=0)))
            self.result.write_bytes(encode({'aggregate': {'shuffled_context': {'mrr': {'mean': 0.5}}}}))
        plan, finish = verify_capture(self.directory)
        self.assertEqual(plan['selection']['kind'], 'best_checkpoint')
        self.assertTrue(finish['results']['ineffective_shuffle'])


class CapturedDecisionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.run = self.base / 'run'
        self.fixture = self.base / 'fixture'
        create_run(self.fixture)
        self.run.mkdir()
        config, _ = read(self.fixture / 'configuration.json')
        config['provenance_schema'] = 1
        config['implementation_sha256']['pg_research_common.py'] = 'a'*64
        (self.run / 'configuration.json').write_bytes(encode(config))
        (self.run / 'vector_index.json').write_bytes((self.fixture / 'vector_index.json').read_bytes())
        self.criteria = self.base / 'criteria.json'
        self.criteria.write_bytes(encode([dict(metric='mrr', direction='MAXIMISE', threshold=0.5)]))

    def _capture(self, criteria=None):
        with observations(self.run, criteria) as elapsed:
            (self.run / 'baseline.json').write_bytes(b'{}')
            (self.run / 'seed-17').mkdir()
            for name in ['summary.json', 'seed-17/comparison.json']:
                (self.run / name).write_bytes((self.fixture / name).read_bytes())
            elapsed[17] = 52
        return load_comparison(self.run, 17)

    def test_registered_policy_must_agree_with_capture(self):
        comparison = self._capture(self.criteria)
        prepare(comparison, self.base / 'prepared')
        evidence, _ = read(self.base / 'prepared' / 'run.json')
        self.assertEqual(json.loads(comparison.result)['outcomeSha256'], evidence['outcomeSha256'])
        policy = example_policy(comparison)
        for key in ('runId', 'wallTimeMillis', 'environmentSha256', 'criteriaDefinedAt', 'criteria'):
            policy[key] = evidence[key]
        policy['occurredAt'] = evidence['finishedAt']
        self.assertEqual(build_decision(comparison, policy)['run']['wallTimeMillis'], 52)
        for edit in [dict(criteria=[dict(metric='mrr', direction='MAXIMISE', threshold=0.3)]),
                     dict(runId='other'), dict(wallTimeMillis=5000), dict(environmentSha256='e'*64),
                     dict(criteriaDefinedAt='2000-01-01T00:00:00Z'), dict(occurredAt=evidence['criteriaDefinedAt'])]:
            with self.assertRaises(ValueError):
                build_decision(comparison, {**policy, **edit})
        self.assertEqual(audit_history([self.run])['records'][0]['capture']['status'], 'COMPLETED')
        (self.run / 'baseline.json').write_bytes(b'{"modified":true}')
        with self.assertRaises(ValueError):
            load_comparison(self.run, 17)
        self.assertEqual(audit_history([self.run])['totals']['statuses'], {'mismatch': 1})

    def test_exploratory_run_cannot_be_promoted_after_scoring(self):
        comparison = self._capture()
        with self.assertRaisesRegex(ValueError, 'Exploratory'):
            build_decision(comparison, example_policy(comparison))
        (self.run / 'provenance').rename(self.base / 'missing')
        with self.assertRaises(ValueError):
            load_comparison(self.run, 17)

    def test_invalid_criteria_stop_before_evaluation(self):
        self.criteria.write_bytes(b'[]')
        with self.assertRaises(ValueError), observations(self.run, self.criteria):
            self.fail('Invalid criteria reached scoring')
        self.assertFalse((self.run / 'summary.json').exists())
