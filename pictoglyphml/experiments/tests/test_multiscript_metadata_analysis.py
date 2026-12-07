"""Test exact source joins and non-inference of image labels."""
import tempfile
import unittest
from pathlib import Path
from pictoglyphml.experiments.multiscript_metadata_analysis import coverage

class MetadataTests(unittest.TestCase):
    def test_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'profile.csv').write_text('source,valid\na,10\nb,20\n');(p/'cat.csv').write_text('source,targets,licence\na,"[""x"",""y""]",review\n')
            rows=coverage(p/'profile.csv',p/'cat.csv');self.assertEqual(rows[0]['target_count'],2);self.assertFalse(rows[1]['catalogue_match']);self.assertEqual(rows[1]['target_count'],0)
