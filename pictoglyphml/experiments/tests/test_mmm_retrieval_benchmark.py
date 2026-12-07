import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pictoglyphml.experiments.mmm_retrieval_benchmark import split_rows, plan, rank_queries, metrics, normalise, source_path


def row(doc, n, label='A1', digest=None, style='STN'):
    return dict(relative_path=f'{style}/{doc}_{n}_{label}.png', source_document=doc, style=style, gardiner_label=label, sha256=digest or f'{n:064x}')


class BenchmarkTests(unittest.TestCase):
    def test_groups_and_duplicates(self):
        rows = [row('a', 1), row('b', 2, digest=f'{1:064x}'), row('a', 3, style='ABD'), row('c', 4), row('d', 5), row('e', 6)]
        result = split_rows(rows, 17)
        linked = [r for r in result if r['source_document'] in ('a', 'b')]
        self.assertEqual(len({r['partition'] for r in linked}), 1)
        self.assertEqual(sum(r['benchmark_status'] == 'DUPLICATE' for r in result), 1)
        self.assertEqual(result, split_rows(list(reversed(rows)), 17))

    def test_conflicting_labels(self):
        rows = [row('a', 1), row('b', 2, 'D1', f'{1:064x}'), row('c', 3), row('d', 4), row('e', 5)]
        self.assertEqual(sum(r['benchmark_status'] == 'CONFLICTING_LABELS' for r in split_rows(rows, 17)), 2)

    def test_plan_reuse(self):
        rows = [row(str(i), i + 1) for i in range(10)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with (root / 'manifest.csv').open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            first = plan(root / 'manifest.csv', root / 'out', 17)
            self.assertEqual(first, plan(root / 'manifest.csv', root / 'out', 17))
            with self.assertRaises(ValueError):
                plan(root / 'manifest.csv', root / 'out', 18)

    def test_retrieval_unsupported(self):
        refs = [row('a', 1, 'A1'), row('b', 2, 'D1')]
        queries = [row('c', 3, 'A1'), row('d', 4, 'G1'), row('e', 5, 'D1')]
        result = rank_queries(queries, refs, np.array([[1,0],[1,0],[1,0]]), np.eye(2), 'rgb')
        self.assertEqual([r['rank'] for r in result], [1,0,2])
        scores = metrics(result)
        self.assertEqual(scores['supported_queries']['top_1'], .5)
        self.assertAlmostEqual(scores['all_queries']['mrr'], .5)

    def test_normalise(self):
        np.testing.assert_allclose(normalise([[3,4]]), [[.6,.8]])
        with self.assertRaises(ValueError):
            normalise([[0,0]])

    def test_path_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                source_path(Path(temp), '../outside')


if __name__ == '__main__':
    unittest.main()
