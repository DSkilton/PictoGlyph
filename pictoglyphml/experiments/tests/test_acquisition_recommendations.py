"""Ensure missing source counts and deferred acquisition stay distinct."""
import tempfile
import unittest
from pathlib import Path
from pictoglyphml.experiments.acquisition_recommendations import recommend

class AcquisitionTests(unittest.TestCase):
    def test_deferred(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'profile.csv';p.write_text('source,valid\nmet,100\n')
            common={'effort':1,'annotations':3,'research_priority':3}
            rows=recommend(p,[dict(common,name='MET',source='met',status='DEFERRED'),dict(common,name='Other',source='missing',status='VERIFY_DOWNLOAD')])
            self.assertEqual(rows[0]['name'],'Other');self.assertIsNone(rows[0]['observed_source_records']);self.assertIsNone(rows[1]['heuristic_score']);self.assertEqual(rows[1]['observed_source_records'],100)
