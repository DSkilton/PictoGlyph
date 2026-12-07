"""Check reproducible clusters and invalid candidate counts."""
import unittest
import numpy as np
from pictoglyphml.experiments.feature_clustering import compare


class ClusteringTests(unittest.TestCase):
    def test_separated_groups(self):
        z = np.array([[0,0],[0,.1],[.1,0],[10,10],[10,10.1],[10.1,10]])
        models, rows = compare(z,(2,))
        self.assertGreater(rows[0]['silhouette'],.9)
        self.assertEqual(len(set(models[2].labels_[:3])),1)
        self.assertNotEqual(models[2].labels_[0],models[2].labels_[3])
        other,_ = compare(z,(2,))
        np.testing.assert_array_equal(models[2].labels_,other[2].labels_)

    def test_invalid_counts(self):
        models, rows = compare(np.ones((4,2)),(2,4))
        self.assertEqual(models,{})
        self.assertTrue(all(r['status']=='INSUFFICIENT_DISTINCT_ROWS' for r in rows))
