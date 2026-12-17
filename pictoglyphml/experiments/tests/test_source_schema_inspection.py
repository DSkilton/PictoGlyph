"""Ensure the schema inspector describes data without executing or extracting it."""
import tempfile
import unittest
import zipfile
from pathlib import Path
from pictoglyphml.datasets.acquisition.source_schema_inspection import describe, analyse


class SourceInspectionTests(unittest.TestCase):
    def test_nonexecuting_inspection(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);src=root/'source';src.mkdir()
            (src/'database.js').write_text('const records = [{"sign":"AB01"}]; throw new Error("do not execute");')
            (src/'metadata.jsonl').write_text('{"id":1,"image":{"path":"a.jpg"}}\n')
            with zipfile.ZipFile(src/'archive.zip','w') as archive: archive.writestr('../escape.txt','not extracted')
            self.assertEqual(describe(src/'database.js')['declarations'],['records'])
            self.assertFalse(describe(src/'archive.zip')['extracted'])
            out=root/'report';result=analyse(src,out)
            self.assertEqual(result['files_seen'],3)
            self.assertTrue((out/'schemas.json').is_file())
            self.assertFalse((root/'escape.txt').exists())
