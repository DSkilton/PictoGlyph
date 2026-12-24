import json
import tempfile
import unittest
from pathlib import Path

from pictoglyphml.provenance.example import create_run
from pictoglyphml.provenance.files import encode, read, sha256
from pictoglyphml.provenance.observations import BASE_MODELS, CONTROLS, load_comparison


class ObservationEvidenceTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.run = Path(root.name) / 'run'
        create_run(self.run)

    def update(self, path, change):
        file = self.run / path
        value, _ = read(file)
        change(value)
        file.write_bytes(encode(value))

    def test_digest_manifests_omit_private_fields(self):
        self.update('configuration.json', lambda data: data['arguments'].update(output='/private/location'))
        self.update('vector_index.json', lambda rows: rows[1]['relevance'].update(reviewer='private@example.org'))
        item = load_comparison(self.run, 17)
        self.assertEqual(item, load_comparison(self.run, 17))
        self.assertEqual(set(item.metrics), BASE_MODELS)
        self.assertEqual(item.metrics['learned_joint']['mrr'], 0.825)
        self.assertEqual(len(set(item.parameters.values())), 4)
        for value in (b'private', b'synthetic-01', b'group-1', b'reviewer'):
            self.assertNotIn(value, item.dataset + item.result)
        result = json.loads(item.result)
        self.assertEqual(result['datasetSha256'], sha256(item.dataset))
        self.assertEqual(result['comparisonSha256'], sha256((self.run / 'seed-17/comparison.json').read_bytes()))

    def test_held_out_manifest_wins_over_validation_label(self):
        (self.run / 'evaluation_manifest.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Held-out'):
            load_comparison(self.run, 17)

    def test_missing_development_assurance_is_rejected(self):
        self.update('configuration.json', lambda data: data['profile'].pop('test_vectors_excluded'))
        with self.assertRaises(ValueError):
            load_comparison(self.run, 17)

    def test_review_evidence_is_bound_even_when_scores_are_unchanged(self):
        before = load_comparison(self.run, 17)
        self.update('vector_index.json', lambda rows: rows[0]['relevance'].update(evidence='Changed review'))
        after = load_comparison(self.run, 17)
        self.assertNotEqual(before.dataset, after.dataset)
        self.assertNotEqual(before.result, after.result)
        self.assertNotIn(b'Changed review', after.dataset + after.result)

    def test_refuses_mixed_membership_duplicate_and_unreviewed_rows(self):
        path = self.run / 'vector_index.json'
        original = path.read_bytes()
        for edit in (lambda rows: rows[-1].update(partition='test'),
                     lambda rows: rows[1].update(observation_id=rows[0]['observation_id']),
                     lambda rows: rows[-1].update(revision_sha256=rows[0]['revision_sha256']),
                     lambda rows: rows[0]['relevance'].update(reviewer='')):
            path.write_bytes(original)
            self.update(path.name, edit)
            with self.assertRaises(ValueError):
                load_comparison(self.run, 17)

    def test_refuses_unknown_seed_and_changed_scores(self):
        with self.assertRaises(ValueError):
            load_comparison(self.run, 42)
        self.update('seed-17/comparison.json', lambda data: data['learned_late'].update(mrr=0.91))
        with self.assertRaisesRegex(ValueError, 'Comparison'):
            load_comparison(self.run, 17)

    def test_cross_checks_every_seed_and_aggregate(self):
        self.update('configuration.json', lambda data: data['arguments'].update(seeds=[17, 42]))
        self.update('summary.json', lambda data: data['per_seed'].append(data['per_seed'][0]))
        with self.assertRaises(ValueError):
            load_comparison(self.run, 17)
        (self.run / 'seed-42').mkdir()
        (self.run / 'seed-42/comparison.json').write_bytes((self.run / 'seed-17/comparison.json').read_bytes())
        first = load_comparison(self.run, 17)
        second = load_comparison(self.run, 42)
        self.assertEqual(first.dataset, second.dataset)
        self.assertNotEqual(first.result, second.result)
        self.assertNotEqual(first.parameters, second.parameters)
        self.update('summary.json', lambda data: data['aggregate']['learned_joint']['mrr'].update(std=0.1))
        with self.assertRaisesRegex(ValueError, 'aggregate'):
            load_comparison(self.run, 42)

    def test_refuses_invalid_counts_or_scores_even_with_corresponding_summary(self):
        for changes in ({'top_1': True}, {'mrr': 1.25}, {'top_5': 0.1}, {'queries': 9},
                        {'unsupported': 2}, {'top_score_tied_queries': -1}, {'extra': 'private'}):
            values = read(self.run / 'seed-17/comparison.json')[0]
            values['learned_late'] = dict(values['learned_joint'], **changes)
            (self.run / 'seed-17/comparison.json').write_bytes(encode(values))
            self.update('summary.json', lambda data: data.update(per_seed=[values]))
            with self.assertRaises(ValueError):
                load_comparison(self.run, 17)

    def test_controls_remain_in_evidence_but_cannot_win(self):
        self.update('configuration.json', lambda data: data['arguments'].update(attention=True, ablation=True))
        models = CONTROLS | {'learned_joint_attention'}
        with self.assertRaises(ValueError):
            load_comparison(self.run, 17)
        scores = read(self.run / 'seed-17/comparison.json')[0]
        summary = read(self.run / 'summary.json')[0]
        for name in models:
            scores[name] = scores['learned_joint']
            summary['aggregate'][name] = summary['aggregate']['learned_joint']
        summary['per_seed'] = [scores]
        (self.run / 'seed-17/comparison.json').write_bytes(encode(scores))
        (self.run / 'summary.json').write_bytes(encode(summary))
        item = load_comparison(self.run, 17)
        self.assertEqual(set(item.metrics), BASE_MODELS | {'learned_joint_attention'})
        self.assertEqual(set(json.loads(item.result)['metrics']), set(scores))

    def test_rejects_nonstandard_json_and_missing_evidence(self):
        path = self.run / 'configuration.json'
        for data in (b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e500}', b'{}', b'\xff'):
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                load_comparison(self.run, 17)
        path.unlink()
        with self.assertRaises(ValueError):
            load_comparison(self.run, 17)
