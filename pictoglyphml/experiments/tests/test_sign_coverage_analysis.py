"""Test zero and rare reference counts and prevent mixed evidence accounting."""
import unittest
from pictoglyphml.experiments.sign_coverage_analysis import measure


class SignCoverageTests(unittest.TestCase):
    def test_exact_counts(self):
        catalogue=[{'namespace':ns,'sign_id':s} for ns,s in [('maya','01'),('maya','1'),('linear-a','1')]]
        observation={'namespace':'maya','sign_id':'1','observation_id':'g1','source':'graphs','evidence_type':'SOURCE_GRAPH_REFERENCE','identity_status':'EXACT_CATALOGUE_REFERENCE','artefact_ids':['a','a'],'source_declared_image_sha256':'f'*64}
        rows,unknown=measure(catalogue,[observation,dict(observation,observation_id='g2',sign_id='missing')],10)
        result={(r[0],r[1]):r[2:] for r in rows}
        self.assertEqual(result['maya','1'],(1,1,1,'RARE_GRAPH_REFERENCE'))
        self.assertEqual(result['maya','01'][0],0)
        self.assertEqual(result['linear-a','1'][0],0)
        self.assertEqual(unknown['maya','missing'],1)
        with self.assertRaises(ValueError): measure(catalogue,[observation,observation],10)
        with self.assertRaises(ValueError): measure(catalogue,[dict(observation,evidence_type='IMAGE_VERIFIED')],10)

    def test_threshold(self):
        with self.assertRaises(ValueError): measure([],[],0)
