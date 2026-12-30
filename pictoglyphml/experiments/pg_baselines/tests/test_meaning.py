import io
import json
import unittest
from contextlib import redirect_stdout

import numpy as np

from pictoglyphml.experiments.pg_baselines import archaeological_cohort, interpretation_ranker as ranker, interpretations, meaning
from pictoglyphml.experiments.pg_baselines.tests import test_archaeological_cohort as fixtures
from pictoglyphml.experiments.pg_extended_research import common


class Meaning(unittest.TestCase):
    def test_verified_targets_do_not_enter_inputs_or_change_their_predictions(self):
        source = fixtures.ArchaeologicalCohort()
        self.addCleanup(source.doCleanups)
        source.setUp()
        source.choices[1]['label'] = 'A'
        source.records[1]['metadata']['material']['value'] = 'other'
        for obs in source.records:
            del obs['metadata']['trade_routes']
        source.write_reviewed_fixture()
        cohort = source.root / 'crops'
        archaeological_cohort.prepare(source.export, source.decisions, source.holdout, source.images, cohort, for_interpretation=True)
        pin = common.sha(cohort / 'validation.json')
        path = source.root / 'blank.csv'
        with redirect_stdout(io.StringIO()):
            meaning.main(['template', '--cohort', str(cohort), '--cohort-sha256', pin, '--output', str(path)])
        blank = common.read_csv(path)
        self.assertNotIn('occ-3', {row['id'] for row in blank})
        targets = [row for row in blank if row['target'] == 'sense_id']
        for row, value in zip(targets, ['first', 'second', 'first'], strict=True):
            row.update(status='VERIFIED', value=value, reviewer='test', evidence='test only')
        predictions = []
        for index, answer in enumerate(['first', 'unseen', None]):
            review, out = source.root / f'panel{index}.csv', source.root / f'out{index}'
            targets[2]['value'] = answer
            common.csv_write(review, targets[:2] if answer is None else targets, interpretations.COLUMNS)
            report = meaning.run(cohort, pin, review, common.sha(review), out)
            self.assertEqual(len(report['targets']), 10)
            self.assertEqual(report['targets']['reading']['status'], 'BLOCKED_DATA')
            self.assertEqual(report['targets']['material']['status'], 'SCORED')
            table = {r['target']: r for r in common.read_csv(out / 'overview.csv')}
            self.assertEqual(table['reading']['image_metadata_top1'], '')
            self.assertEqual(table['sense_id']['image_metadata_top1'], ['1.0', '0.0', ''][index])
            task = report['targets']['sense_id']
            self.assertEqual(task['status'], 'SCORED' if answer else 'UNSCORED')
            joint = task['models']['image_metadata']
            self.assertEqual(joint['ambiguous_scored'], int(bool(answer)))
            self.assertEqual(joint['top1'], [1., 0., None][index])
            self.assertEqual(joint['coverage'], 0 if answer else None)
            records = [json.loads(line) for line in (out / 'predictions.jsonl').read_text().splitlines()]
            predictions.append(next(row['models'] for row in records if row['target'] == 'sense_id'))
            self.assertNotIn('occ-2', (out / 'training_evidence.jsonl').read_text())
            self.assertNotIn('occ-3', (out / 'predictions.jsonl').read_text())
        self.assertEqual(predictions[0], predictions[1])
        self.assertEqual(predictions[0], predictions[2])
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            meaning.run(cohort, '0' * 64, path, common.sha(path), source.root / 'invalid')
        self.assertFalse((source.root / 'invalid').exists())

    def test_a_hidden_attribute_and_its_direct_proxies_cannot_change_ranking(self):
        rows = [dict(id=str(i), label='same', group=str(i), partition='train' if i < 4 else 'validation') for i in range(5)]
        vectors = np.ones((5, 1))
        contexts = [dict(material=str(i % 2), location=str(i % 2), route=str(i % 2), date=(i, i)) for i in range(5)]
        answers = {str(i): str(i % 2) for i in range(5)}

        def predict(target, values):
            out = io.StringIO()
            ranker.evaluate(target, answers, rows, vectors, np.zeros_like(vectors), values, out)
            return json.loads(out.getvalue())['models']

        for target, change in [('period', {'date': (1, 1)}), ('material', {'material': '1'}),
                               ('location', {'location': '1', 'route': '1'}), ('route', {'route': '1', 'location': '1'})]:
            with self.subTest(target=target):
                test = [*contexts[:-1], contexts[-1] | change]
                self.assertEqual(predict(target, contexts), predict(target, test))
        joint = predict('sense_id', contexts)['image_metadata']
        self.assertEqual(joint['decision'], 'suggest')
        self.assertEqual(joint['candidates'][0]['groups'], 2)
        self.assertEqual({e['id'] for e in joint['candidates'][0]['references']}, {'0', '2'})
        self.assertEqual(predict('sense_id', contexts)['image']['decision'], 'abstain')

    def test_companions_ignore_self_other_observations_and_opposite_partition(self):
        rows = [dict(partition=p, group='a', observation_id=obs, revision_sha256='r')
                for p, obs in [('train', 'o'), ('train', 'o'), ('validation', 'o'), ('train', 'elsewhere')]]
        vectors = np.eye(4)
        result = ranker.companion_images(rows, vectors)
        np.testing.assert_equal(result[:2], vectors[[1, 0]])
        np.testing.assert_equal(result[2:], np.zeros((2, 4)))

    def test_repeated_crops_do_not_create_independent_support(self):
        result = ranker.rank({'a': [0, 1, 2], 'b': [3]}, ['one', 'one', 'one', 'two'], list('abcd'), np.array([1., 1., 1., .5]))
        self.assertEqual(result['decision'], 'abstain')
        self.assertEqual(result['candidates'][0]['groups'], 1)
        self.assertAlmostEqual(result['candidates'][0]['score'], 2 / 3)
        self.assertEqual(ranker.rank({'a': [0]}, ['one'], ['id'], np.array([0.])), dict(decision='abstain', candidates=[]))


if __name__ == '__main__':
    unittest.main()
