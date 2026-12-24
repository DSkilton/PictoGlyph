import unittest

import numpy as np

from pictoglyphml.experiments.pg_spatial_research.robustness.neighbours import Gallery


class GalleryTests(unittest.TestCase):
    def test_whole_manuscript_excluded_and_labels_do_not_affect_ranking(self):
        clean = [[1, 0], [10, 0], [3, 4], [30, 40]]
        groups = ['a', 'a', 'b', 'c']
        gallery = Gallery(clean, groups, [0, 1, 1, 1])
        indices, sims = gallery.rank(clean)
        np.testing.assert_array_equal(indices, [2, 2, 3, 2])
        np.testing.assert_allclose(sims, [.6, .6, 1, 1])
        np.testing.assert_array_equal(indices, Gallery(clean, groups, [1, 1, 2, 1]).rank(clean)[0])
        self.assertEqual(gallery.score(indices), dict(n=4, eligible=4, supported=3, top1=.75))
        with self.assertRaises(ValueError):
            gallery.score([1, 2, 3, 2])

    def test_missing_unknown_and_negative_neighbours(self):
        gallery = Gallery([[1, 0], [-1, 0], [0, 0]], ['a', 'b', 'c'], [-1, -1, 4])
        indices, sims = gallery.rank([[3, 0], [-1, 0], [0, 0]])
        np.testing.assert_array_equal(indices, [1, 0, -1])
        np.testing.assert_allclose(sims, [-1, -1, 0])
        self.assertEqual(gallery.score(indices), dict(n=3, eligible=2, supported=0, top1=0.))

    def test_no_external_manuscript(self):
        gallery = Gallery([[1], [2]], ['a', 'a'], [0, 0])
        indices, sims = gallery.rank([[1], [2]])
        np.testing.assert_array_equal(indices, [-1, -1])
        np.testing.assert_array_equal(sims, [0, 0])
        self.assertEqual(gallery.score(indices), dict(n=2, eligible=0, supported=0, top1=None))

    def test_chunk_boundaries_and_invalid_inputs(self):
        clean = np.ones((257, 2))
        gallery = Gallery(clean, ['a'] * 256 + ['b'], [3] * 257)
        np.testing.assert_array_equal(gallery.rank(clean)[0], [256] * 256 + [0])
        with self.assertRaises(ValueError):
            gallery.rank(clean[:-1])
        with self.assertRaises(ValueError):
            gallery.rank(clean * np.nan)
        with self.assertRaises(ValueError):
            Gallery(np.ones((10_001, 1)), [], [])
