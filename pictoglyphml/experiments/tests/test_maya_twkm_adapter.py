"""Test source identifier audit without requiring Parquet libraries."""
import unittest
from pictoglyphml.experiments.maya_twkm_adapter import TABLES,audit,present

class MayaTests(unittest.TestCase):
    def test_ids(self):
        rows={name:[] for name in TABLES};rows['signs']=[{'sign_no':'001'},{'sign_no':'002'},{'sign_no':'002'}];rows['graphs']=[{'graph_no':'1','sign_no':'001','artefact_ids':['missing']},{'graph_no':'2','sign_no':'002'},{'graph_no':'3','sign_no':1}]
        _,links,issues=audit(rows)
        self.assertEqual([r[-1] for r in links],['EXACT_UNIQUE','AMBIGUOUS','UNRESOLVED','UNRESOLVED']);self.assertTrue(any(r[2]=='DUPLICATE_ID' for r in issues))
    def test_present(self):
        self.assertTrue(present(0));self.assertTrue(present(False));self.assertFalse(present([]));self.assertFalse(present(None))
