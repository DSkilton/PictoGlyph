"""Check outlier thresholds and retained source references."""
import unittest
import numpy as np
from pictoglyphml.experiments.annotation_outlier_review import fences,detect


class OutlierTests(unittest.TestCase):
    def test_zero_iqr(self):
        self.assertEqual(fences(np.array([0,0,0,0,100]))['status'],'ZERO_IQR')
        self.assertIsNone(fences(np.array([0,0,0,0,100]))['upper'])

    def test_missing(self):
        self.assertEqual(fences(np.array([1,np.nan,2]))['status'],'INSUFFICIENT_ROWS')
        self.assertEqual(fences(np.array([1,np.nan,2]))['missing_rows'],1)

    def test_flag_identity(self):
        rows = [dict(annotation_id=str(i),line_id='line',image_sha256='hash',difficulty='EASY',partition='train',x=str(x)) for i,x in enumerate([1,2,3,4,100])]
        summaries,candidates,_ = detect(rows,['x'],'sign')
        self.assertEqual(summaries[0]['high_flags'],1)
        self.assertEqual(candidates[0]['row_id'],'4')
        self.assertEqual(candidates[0]['review_status'],'NEEDS_HUMAN_REVIEW')
        self.assertEqual(len(candidates),1)
