import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pictoglyphml.experiments.pg_baselines.__main__ import arguments, run
from pictoglyphml.experiments.pg_baselines.evaluation import compare_forests, metrics
from pictoglyphml.experiments.pg_baselines.example import create_example
from pictoglyphml.experiments.pg_baselines.inputs import development, encode_context, load_vectors, reviewed_context
from pictoglyphml.experiments.pg_extended_research.common import csv_write, read_csv, sha


class Baselines(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.args = arguments(create_example(self.root))
        self.rows = read_csv(self.args.manifest)
        self.records = read_csv(self.args.context)
        self.ids = [row['id'] for row in self.rows[:-1]]

    def write(self, name, rows):
        path = self.root / name
        csv_write(path, rows, list(rows[0]))
        return path

    def test_d1_and_frozen_replay_match(self):
        first = run(self.args)
        output = self.args.output
        vectors = output / 'vectors.npz'
        with np.load(vectors, allow_pickle=False) as data:
            self.assertEqual(data['ids'].tolist(), self.ids)
            self.assertEqual(data['vectors'].shape, (36, 256))
        self.assertEqual(first['vectors_sha256'], sha(vectors))
        self.assertFalse(first['test_evaluated'])
        self.assertEqual((first['train'], first['validation'], first['supported']), (24, 12, 12))
        self.assertEqual(first['target']['field'], 'label')
        self.assertIn('synthetic shape', first['target']['meaning'])
        self.assertEqual(set(first['models']), {'knn', 'svc', 'forest', 'forest_context'})
        for model in first['models'].values():
            self.assertEqual(set(model['metrics']), {'accuracy', 'precision', 'recall', 'f1'})
        forest, combined = first['models']['forest'], first['models']['forest_context']
        self.assertEqual(forest['parameters'], combined['parameters'])
        self.assertEqual(combined['features'], forest['features'] + first['context']['columns'])
        paired = first['context_vs_image']
        self.assertAlmostEqual(paired['accuracy_delta'], combined['metrics']['accuracy'] - forest['metrics']['accuracy'])
        self.assertAlmostEqual(paired['accuracy_delta'], (paired['gained'] - paired['lost']) / 12)
        self.assertEqual(paired['groups'], 6)
        self.assertEqual(json.loads((output / 'metrics.json').read_text()), first)
        self.assertEqual([r['id'] for r in read_csv(output / 'validation_predictions.csv')], self.ids[24:])
        self.args.image_root = None
        self.args.vectors, self.args.vectors_sha256 = vectors, sha(vectors)
        self.args.output = self.root / 'replay'
        self.assertEqual(run(self.args), first)
        with self.assertRaises(FileExistsError):
            run(self.args)

    def test_checksum_and_approval_failures(self):
        for name, change in [('manifest', {'release_sha256': '0' * 64}), ('context', {'context_sha256': '0' * 64})]:
            with self.subTest(name=name):
                args = type(self.args)(**(vars(self.args) | change))
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    run(args)
        for i, change in enumerate([{'label_kind': 'location'}, {'training_approved': 'false'}, {'group': 'g0'}, {'group': 'reserved'},
                                    {'label': ''}, {'id': '3'}, {'sha256': self.rows[0]['sha256']}]):
            with self.subTest(change=change):
                rows = self.rows.copy()
                rows[24] = rows[24] | change
                path = self.write(f'changed-{i}.csv', rows)
                with self.assertRaises(ValueError):
                    development(path, sha(path))
        self.assertFalse(self.args.output.exists())

    def test_changed_development_image(self):
        (self.args.image_root / '1.png').write_bytes((self.args.image_root / '0.png').read_bytes())
        with self.assertRaisesRegex(ValueError, 'Image checksum'):
            run(self.args)
        self.assertFalse((self.args.output / 'metrics.json').exists())

    def test_external_archive_alignment_and_unsupported_validation(self):
        path = self.root / 'vectors.npz'
        images = []
        for row in self.rows[:-1]:
            with Image.open(self.args.image_root / row['image_path']) as image:
                images.append(np.array(image, dtype=np.float32).ravel())
        vectors = np.stack(images)
        np.savez(path, ids=self.ids[::-1], vectors=vectors[::-1])
        self.rows[24]['label'] = 'unseen'
        manifest = self.write('release/external.csv', self.rows)
        args = arguments(['--manifest', str(manifest), '--release-sha256', sha(manifest), '--vectors', str(path),
                          '--vectors-sha256', sha(path), '--profile', 'synthetic toy vectors', '--output', str(self.args.output)])
        report = run(args)
        self.assertEqual(set(report['models']), {'knn', 'svc', 'forest'})
        self.assertEqual(report['supported'], 11)
        predictions = read_csv(args.output / 'validation_predictions.csv')
        self.assertEqual(predictions[0]['supported'], 'False')
        correct = sum(row['label'] == row['knn'] for row in predictions)
        self.assertAlmostEqual(report['models']['knn']['metrics']['accuracy'], correct / 12)
        self.assertNotIn('context_vs_image', report)
        actual, _ = load_vectors(path, sha(path), self.rows[:-1], sha(manifest), args.profile)
        np.testing.assert_allclose(actual, vectors / np.linalg.norm(vectors, axis=1, keepdims=True))

    def test_malformed_and_held_out_caches(self):
        path = self.root / 'bad.npz'
        x = np.ones((len(self.ids), 3))
        invalid = [
            {'ids': [*self.ids[:-1], 'held']}, {'ids': [*self.ids[:-1], 'extra']},
            {'ids': [*self.ids[:-1], '0']}, {'ids': self.ids[:-1]}, {'ids': [self.ids]},
            {'vectors': x[:, 0]}, {'vectors': x * np.nan}, {'vectors': x * 0}, {'vectors': x[:-1]},
            {'vectors': x.astype(object)}, {'release_sha256': 'f' * 64}, {'profile': 'another'},
        ]
        for i, change in enumerate(invalid):
            with self.subTest(case=i):
                np.savez(path, **({'ids': self.ids, 'vectors': x} | change))
                with self.assertRaises(ValueError):
                    load_vectors(path, sha(path), self.rows[:-1], self.args.release_sha256, 'fixture')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            load_vectors(path, '0' * 64, self.rows[:-1], self.args.release_sha256, 'fixture')

    def test_reviewed_context_guards(self):
        for i, change in enumerate([{'id': 'held'}, {'id': '1'}, {'sha256': 'f' * 64}, {'date_end': '-2000'},
                                    {'date_start': ''}, {'location': 'conflict'}, {'reviewer': 'unknown'},
                                    {'evidence': ''}, {'label': 'target'}]):
            with self.subTest(change=change):
                rows = [self.records[0] | change, *self.records[1:]]
                path = self.write(f'context-{i}.csv', rows)
                with self.assertRaises(ValueError):
                    reviewed_context(path, sha(path), self.rows[:-1])

    def test_training_vocabulary_and_missing_values(self):
        raw = reviewed_context(self.args.context, self.args.context_sha256, self.rows[:-1])
        features, _ = encode_context(raw, 24)
        raw[24] = {'location': 'validation only'}
        raw[25] = {}
        changed, summary = encode_context(raw, 24)
        np.testing.assert_array_equal(features[:24], changed[:24])
        self.assertEqual(summary['coverage']['location']['validation_unseen'], 1)
        self.assertEqual(summary['coverage']['midpoint']['validation'], 10)
        self.assertEqual(changed[24:26].sum(), 0)
        for row in raw[:24]:
            row.pop('route')
        with self.assertRaisesRegex(ValueError, 'route'):
            encode_context(raw, 24)

    def test_scores_and_single_group_pairing(self):
        truth = np.array(list('aabc'))
        image = np.array(list('abba'))
        result = metrics(truth, image)
        self.assertEqual(result['accuracy'], .5)
        self.assertAlmostEqual(result['precision'], 1 / 3)
        self.assertAlmostEqual(result['recall'], .5)
        self.assertAlmostEqual(result['f1'], 7 / 18)
        paired = compare_forests(truth, image, truth, ['one'] * 4, 17)
        self.assertEqual((paired['gained'], paired['lost'], paired['accuracy_delta']), (2, 0, .5))
        self.assertIsNone(paired['group_bootstrap_95'])


if __name__ == '__main__':
    unittest.main()
