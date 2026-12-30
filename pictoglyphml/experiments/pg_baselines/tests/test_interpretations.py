import tempfile
import unittest
from pathlib import Path

from pictoglyphml.experiments.pg_baselines import interpretations as labels
from pictoglyphml.experiments.pg_extended_research import common


class Interpretations(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / 'interpretations.csv'
        self.rows = [dict(id=str(i), partition=part, sha256=str(i) * 64, revision_sha256=letter * 64, group=group)
                     for i, (part, letter, group) in enumerate([('train', 'a', 'A'), ('train', 'a', 'A'), ('validation', 'b', 'B')])]
        self.review = dict(self.rows[0], target='reading', value='š', status='VERIFIED', reviewer='test', evidence='fixture')

    def read(self, entries, fields=labels.COLUMNS):
        self.path.unlink(missing_ok=True)
        common.csv_write(self.path, entries, fields)
        return labels.load(self.path, common.sha(self.path), self.rows)

    def test_template_carries_no_answers_or_approvals(self):
        labels.template(self.path, self.rows)
        entries = common.read_csv(self.path)
        self.assertEqual(len(entries), 21)
        self.assertTrue(all(not entry[k] for entry in entries for k in ('value', 'status', 'reviewer', 'evidence')))
        self.assertEqual(labels.load(self.path, common.sha(self.path), self.rows), dict.fromkeys(labels.TARGETS, {}))
        with self.assertRaises(FileExistsError):
            labels.template(self.path, self.rows)
        self.path.unlink()
        with self.assertRaises(ValueError):
            labels.template(self.path, [self.rows[0], dict(self.rows[2], partition='test')])
        self.assertFalse(self.path.exists())

    def test_keep_only_verified_targets_and_their_own_evidence(self):
        other = dict(self.review, **self.rows[2], target='sense_id', value='example', evidence='held out')
        entries = [self.review, other]
        for status, target in zip(('MODEL_SUGGESTED', 'AMBIGUOUS', 'UNCERTAIN', 'SOURCE_RECORDED'), labels.TARGETS[:3] + ('language',)):
            entries.append(dict(self.review, status=status, target=target))
        answers = self.read(entries)
        self.assertEqual(sum(map(len, answers.values())), 2)
        self.assertEqual(answers['reading']['0']['value'], 'š')
        self.assertEqual(answers['sense_id']['2']['evidence'], 'held out')
        self.assertNotIn('0', answers['sense_id'])

    def test_reject_stale_partial_or_ambiguous_reviews(self):
        for change in [{'id': 'held'}, {'sha256': 'f' * 64}, {'revision_sha256': '0' * 64}, {'target': 'label'},
                       {'reviewer': 'unknown'}, {'evidence': ''}, {'value': 'x | y'}, {'value': 'x/y'}, {'value': '["x"]'},
                       {'value': ''}, {'status': ''}, {'status': 'CONFIRMED'}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read([self.review | change])
        with self.assertRaises(ValueError):
            self.read([self.review], labels.COLUMNS + ('translation',))
        with self.assertRaises(ValueError):
            self.read([self.review, dict(self.review, status='UNCERTAIN')])
        with self.assertRaises(ValueError):
            labels.load(self.path, 'f' * 64, self.rows)

    def test_period_cannot_disagree_within_an_artefact(self):
        first = dict(self.review, target='period', value='p1')
        other = dict(first, **self.rows[1], value='p2')
        with self.assertRaisesRegex(ValueError, 'Conflicting periods'):
            self.read([first, other])
        self.assertEqual(len(self.read([first, dict(other, value='p1')])['period']), 2)


if __name__ == '__main__':
    unittest.main()
