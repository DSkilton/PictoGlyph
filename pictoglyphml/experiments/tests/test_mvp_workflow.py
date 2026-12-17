import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pictoglyphml.experiments import mvp_workflow as w


class WorkflowTest(unittest.TestCase):
    def test_audit_is_never_restarted(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            self.assertIsNone(w.wait_audit(p, False, 0))
            (p/'summary.json').write_text(json.dumps({'status':'LIBRARY_COVERAGE_AUDIT','root':d}))
            self.assertIsNone(w.wait_audit(p, False, 0))
            (p/'issues.json').write_text('[]')
            (p/'inventory.csv').write_text('path\n')
            self.assertEqual(w.wait_audit(p, False, 0)['status'],'LIBRARY_COVERAGE_AUDIT')
    def test_pilot_compatibility_preserves_input(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); a = p/'reviews-approved.json'; b = p/'reviews-devanagari-pilot.json'
            item = {'recordId':'a','decision':'SINGLE_SIGN','geometry':{'x':0,'y':0,'width':1,'height':1},'reviewer':'DS','evidence':'one sign','scriptKey':''}
            a.write_text(json.dumps({'manifestSha256':'x','reviews':[item]})); original = a.read_bytes()
            b.write_text(json.dumps({'manifestSha256':'x','reviews':[{**item,'scriptKey':'devanagari'}]}))
            output = w.preserve_pilot(p,a)
            self.assertEqual(json.loads(output.read_text())['reviews'][0]['scriptKey'],'devanagari')
            self.assertEqual(a.read_bytes(),original)
    def test_workflow_report_persists_state(self):
        with tempfile.TemporaryDirectory() as d:
            work = w.Workflow(Path(d)/'run');work.record('met-validation','BLOCKED',reason='review missing')
            self.assertEqual(json.loads((work.output/'workflow.json').read_text())['stages']['met-validation']['status'],'BLOCKED')
    def test_discovery_uses_prepared_original_exports(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=root/'multiscript-archives-v2-a';old.mkdir();incomplete=root/'multiscript-archives-v2-b';incomplete.mkdir();other=root/'mvp-workflow-a';other.mkdir()
            for p in [old,other]:
                for name in ('summary.json','observations.jsonl','embeddings.npz'):(p/name).touch()
            self.assertEqual(w.source_runs(root),[old])

if __name__=='__main__':unittest.main()
