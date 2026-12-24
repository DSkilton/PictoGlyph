import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from pictoglyphml.provenance.__main__ import example_policy, main
from pictoglyphml.provenance.decision import build_decision
from pictoglyphml.provenance.example import create_run
from pictoglyphml.provenance.files import encode, read, sha256
from pictoglyphml.provenance.observations import load_comparison


class DecisionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / 'experiment'
        create_run(self.directory)
        self.run = load_comparison(self.directory, 17)
        self.policy = example_policy(self.run)

    def dispositions(self):
        result = build_decision(self.run, self.policy)
        return {model['id']: model['disposition'] for model in result['candidates']}

    def test_matches_cross_language_fixture(self):
        decision = build_decision(self.run, self.policy)
        self.assertEqual(sha256(encode(decision)), '9c6a58f48f62f457e8598bc8c54e902bafe971fd4921392f7197087609e9fa7d')
        self.assertEqual(self.dispositions(), {
            'learned_context_layout': 'BELOW_THRESHOLD', 'learned_joint': 'SELECTED',
            'learned_late': 'OUTRANKED', 'learned_visual': 'OUTRANKED'
        })
        self.assertEqual(decision['run']['seed'], 17)
        self.assertEqual(decision['claimKind'], 'SIMULATION')

    def test_explicit_approval_and_override(self):
        review = {'action': 'APPROVED', 'reviewerSha256': 'a' * 64, 'reason': 'COST', 'selectedId': 'learned_joint'}
        self.policy['review'] = review
        self.assertEqual(self.dispositions()['learned_joint'], 'SELECTED')
        review['selectedId'] = 'learned_visual'
        with self.assertRaises(ValueError):
            self.dispositions()
        review['action'] = 'OVERRIDDEN'
        self.assertEqual(self.dispositions()['learned_joint'], 'OVERRIDDEN')
        self.assertEqual(self.dispositions()['learned_visual'], 'SELECTED')
        review['reviewerSha256'] = 'reviewer name'
        with self.assertRaises(ValueError):
            self.dispositions()

    def test_inclusive_ties_and_criterion_priority(self):
        with self.assertRaises(TypeError):
            self.run.metrics['learned_joint']['mrr'] = 0.735
        comparison = self.directory / 'seed-17/comparison.json'
        summary = self.directory / 'summary.json'
        values = read(comparison)[0]
        values['learned_joint']['top_score_tied_queries'] = 1
        comparison.write_bytes(encode(values))
        summary.write_bytes(encode(dict(read(summary)[0], per_seed=[values])))
        self.run = load_comparison(self.directory, 17)
        self.policy = example_policy(self.run)
        self.policy['criteria'] = [{'metric': 'top_10', 'threshold': 1, 'direction': 'MAXIMISE'}]
        self.assertEqual(self.dispositions()['learned_joint'], 'SELECTED')
        self.policy['criteria'].insert(0, {'metric': 'top_score_tied_queries', 'threshold': 1, 'direction': 'MINIMISE'})
        self.assertEqual(self.dispositions()['learned_late'], 'SELECTED')

    def test_no_silent_winner_when_every_candidate_misses_threshold(self):
        self.policy['criteria'][0]['threshold'] = 0.95
        with self.assertRaisesRegex(ValueError, 'No candidate'):
            self.dispositions()
        self.policy['review'] = {'action': 'OVERRIDDEN', 'reviewerSha256': 'b' * 64,
                                 'reason': 'DOMAIN_REVIEW', 'selectedId': 'learned_joint'}
        self.assertEqual(self.dispositions()['learned_joint'], 'SELECTED')

    def test_bad_policy_is_rejected(self):
        rule = self.policy['criteria'][0]
        for edit in ({'criteria': []}, {'criteria': [rule, rule]}, {'criteria': [dict(rule, threshold=True)]},
                     {'criteria': [dict(rule, metric='test_score')]}, {'criteria': [dict(rule, direction='MINIMISE')]},
                     {'seed': 42}, {'claimKind': 'TRUTH'}, {'criteriaDefinedAt': '2026-01-02T00:00:00Z'},
                     {'occurredAt': '2026-01-01'}, {'actorId': 'user@example.org'}, {'prompt': 'secret'},
                     {'environmentSha256': 'missing'}, {'wallTimeMillis': 2**63}, {'wallTimeMillis': -1},
                     {'output': dict(self.policy['output'], versionId='version:1')}):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                build_decision(self.run, dict(self.policy, **edit))

    def test_changed_revision_does_not_create_output(self):
        for key in ('dataset', 'output'):
            policy = example_policy(self.run)
            policy[key]['sha256'] = '0' * 64
            (self.root / 'policy.json').write_bytes(encode(policy))
            destination = self.root / 'decision'
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(['export', str(self.directory), str(destination), '--policy', str(self.root / 'policy.json')])
            self.assertFalse(destination.exists())

    def test_cli_preparation_export_and_demo_match_without_overwriting(self):
        demo = self.root / 'demo'
        revisions = self.root / 'revisions'
        output = self.root / 'output'
        with redirect_stdout(io.StringIO()):
            main(['demo', str(demo)])
            main(['prepare', str(self.directory), str(revisions), '--seed', '17'])
            main(['export', str(self.directory), str(output), '--policy', str(demo / 'policy.json')])
        decision, fingerprint = read(output / 'decision.json')
        self.assertEqual(read(demo / 'export/decision.json')[1], fingerprint)
        self.assertEqual(read(revisions / 'dataset.json')[1], decision['dataset']['revision']['sha256'])
        self.assertEqual(read(revisions / 'result.json')[1], decision['output']['sha256'])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(['export', str(self.directory), str(output), '--policy', str(demo / 'policy.json')])
        self.assertEqual(read(output / 'decision.json')[1], fingerprint)
