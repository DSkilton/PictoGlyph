"""Test training scaling and principal component calculations."""
import unittest
import numpy as np
from pictoglyphml.experiments import geometry_analysis as g


class PCATests(unittest.TestCase):
    def test_scaling_missing_constants(self):
        z,mask,fields,means,scales = g.standardise(np.array([[1,2,9],[2,4,9],[3,6,9],[np.nan,8,9]]),('a','b','c'))
        self.assertEqual(fields,['a','b'])
        self.assertEqual(mask.tolist(),[True,True,True,False])
        np.testing.assert_allclose(z.mean(axis=0),0)
        np.testing.assert_allclose(z.std(axis=0,ddof=1),1)

    def test_pca_rank_one(self):
        z = np.array([[-1,-1],[0,0],[1,1]])
        scores,vectors,eigen,ratio = g.pca(z)
        self.assertAlmostEqual(ratio[0],1)
        np.testing.assert_allclose(scores @ vectors,z,atol=1e-12)
        self.assertGreaterEqual(vectors[0,np.argmax(abs(vectors[0]))],0)

    def test_no_training_leak(self):
        lines = {str(i):{'line_id':str(i)} for i in range(3)}
        plan = {str(i):{'partition':p} for i,p in enumerate(('train','test','HOLD'))}
        self.assertEqual([r['line_id'] for r in g.rows_for(lines,{},plan,'line')],['0'])
