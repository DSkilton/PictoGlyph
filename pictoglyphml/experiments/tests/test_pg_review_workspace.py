import hashlib
import io
from contextlib import redirect_stdout
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from pictoglyphml.experiments import pg_review_workspace as workspace


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pack = Path(self.tmp.name)
        (self.pack/'images').mkdir()
        Image.new('RGB', (10, 12), 'white').save(self.pack/'images/a.png')
        sha = workspace.importer.ex.digest(self.pack/'images/a.png')
        rows = [dict(record_id=k,collection='fixture',kind='image',source_root=str(self.pack),path='images/a.png',width=10,height=12,review_image='images/a.png',original_image='images/a.png',review_image_sha256=sha,image_sha256=sha) for k in ('a','b')]
        (self.pack/'manifest.json').write_bytes(workspace.encode({'status':'REVIEW_QUEUE_NOT_TRAINING','records':rows}))
        self.store = workspace.ReviewStore(self.pack)
        self.addCleanup(self.store.close)

    def item(self, key='a', decision='SINGLE_SIGN'):
        return dict(recordId=key,decision=decision,reviewer='Tester',evidence='Reviewed fixture',rightsEvidence='Synthetic fixture',localResearchAllowed=True,geometry=dict(x=0,y=0,width=10,height=12),context={})

    def payload(self, key='a', decision='SINGLE_SIGN'):
        state=self.store.state()
        return dict(manifestSha256=state['manifestSha256'],version=state['version'],review=self.item(key,decision))

    def test_durable_save_reopen_and_backup(self):
        self.assertFalse(self.store.path.exists())
        self.store.save(self.payload())
        first=self.store.path.read_bytes()
        self.store.save(self.payload('b','IRRELEVANT'))
        self.assertEqual(self.store.backup.read_bytes(),first)
        self.assertEqual(len(self.store.state()['reviews']),2)
        self.store.close()
        with_store=workspace.ReviewStore(self.pack)
        try:
            self.assertEqual(len(with_store.state()['reviews']),2)
            self.assertEqual(len(workspace.importer.validated(self.pack,json.loads(with_store.path.read_bytes()))),1)
        finally: with_store.close()

    def test_stale_request_and_invalid_permission(self):
        stale=self.payload('b')
        self.store.save(self.payload())
        before=self.store.path.read_bytes()
        with self.assertRaises(workspace.Conflict): self.store.save(stale)
        invalid=self.payload('b'); invalid['review']['rightsEvidence']=''
        with self.assertRaises(ValueError): self.store.save(invalid)
        self.assertEqual(self.store.path.read_bytes(),before)

    def test_save_without_permission_and_import_exclusion(self):
        pending=self.payload()
        pending['review'].update(localResearchAllowed=False,rightsEvidence='')
        self.store.save(pending)
        self.assertEqual(self.store.state()['reviews'][0]['decision'],'SINGLE_SIGN')
        self.assertFalse(self.store.state()['reviews'][0]['localResearchAllowed'])
        self.store.save(self.payload('b'))
        with patch.object(workspace.importer,'api',return_value={'observation':{'id':1,'revision':2}}) as api:
            out=io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(workspace.importer.submit(self.pack,self.store.path,self.pack),[])
            self.assertIn('\"pending_permission\": 1',out.getvalue())
            api.assert_not_called()
            with redirect_stdout(io.StringIO()):
                results=workspace.importer.submit(self.pack,self.store.path,self.pack,execute=True)
            self.assertEqual([r['recordId'] for r in results],['b'])
            api.assert_called_once()
        checked=workspace.importer.validated(self.pack,self.store.state(),require_permission=False)
        self.assertEqual(len(checked),2)
        with self.assertRaises(ValueError): workspace.importer.validated(self.pack,self.store.state())

    def test_failed_write_preserves_existing_file(self):
        self.store.save(self.payload())
        before=self.store.path.read_bytes()
        with patch.object(workspace,'atomic_write',side_effect=OSError('disk full')):
            with self.assertRaises(OSError): self.store.save(self.payload('b'))
        self.assertEqual(self.store.path.read_bytes(),before)

    def test_no_concurrent_server(self):
        with self.assertRaises(BlockingIOError): workspace.ReviewStore(self.pack)

    def test_http_save_and_origin_guard(self):
        with HTTPServer(('127.0.0.1',0),workspace.handler_for(self.store)) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
            base=f'http://127.0.0.1:{server.server_port}'
            try:
                with urllib.request.urlopen(base+'/api/state') as response: self.assertEqual(json.load(response)['reviews'],[])
                request=lambda origin: urllib.request.Request(base+'/api/review',data=workspace.encode(self.payload()),headers={'Content-Type':'application/json','Origin':origin})
                with self.assertRaises(urllib.error.HTTPError) as error: urllib.request.urlopen(request('http://example.org'))
                self.assertEqual(error.exception.code,403)
                with urllib.request.urlopen(request(base)) as response: self.assertEqual(json.load(response)['count'],1)
                with urllib.request.urlopen(base+'/reviews.json') as response: self.assertEqual(len(json.load(response)['reviews']),1)
                with urllib.request.urlopen(base+'/') as response:
                    self.assertEqual(response.headers['Content-Security-Policy'], "frame-ancestors 'self' http://127.0.0.1:3000 http://localhost:3000")
                    html=response.read()
                    self.assertIn(b'Save &amp; next',html)
                    self.assertNotIn(b'type="checkbox"',html)
            finally: server.shutdown(); thread.join()

    def test_bad_manifest_does_not_overwrite(self):
        self.store.path.write_bytes(b'{"manifestSha256":"wrong","reviews":[]}')
        before=self.store.path.read_bytes()
        with self.assertRaises(ValueError): self.store.state()
        self.assertEqual(self.store.path.read_bytes(),before)


if __name__=='__main__': unittest.main()
