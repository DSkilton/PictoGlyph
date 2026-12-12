import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from pictoglyphml.experiments import pg_met_bulk_screening as bulk, pg_met_localisation as loc, pg_research_common as c, pg_platform_audit as audit, pg_retrieval_demo as demo
from pictoglyphml.experiments.tests import test_pg_met_localisation as fixture


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.base=Path(t.name)

    def test_bulk_resume_and_protocol(self):
        f=fixture.LocalisationTests();f.setUp();self.addCleanup(f.doCleanups)
        f.run_pilot();l=f.base/'loc';v=f.base/'validation';loc.independent_screen(f.batch,l,v,f.encoder,limit=1)
        p=f.batch/'summary.json';j=json.loads(p.read_text());j['indexed_images']=len(f.index);c.write_json(p,j)
        out=f.base/'bulk';a=bulk.run(f.batch,l,v,out,f.encoder,limit=1);self.assertEqual(a['attempted_total'],1)
        with patch.object(bulk.screening,'verify_image',side_effect=AssertionError('resumed row was rescored')):
            b=bulk.run(f.batch,l,v,out,f.encoder,limit=1)
        self.assertEqual(b['scored_images'],1)
        z=bulk.run(f.batch,l,v,out,f.encoder,limit=0);self.assertEqual(z['attempted_total'],3);self.assertFalse(z['training_approved'])
        f.encoder.profile['revision']='different'
        with self.assertRaises(ValueError):bulk.run(f.batch,l,v,out,f.encoder,limit=0)

    def test_unicode_metadata_jsonl(self):
        f=fixture.LocalisationTests(); f.setUp(); self.addCleanup(f.doCleanups)
        f.index[-1]['title']='First\u2028second\u0085third\u2029fourth'
        index=f.batch/'evidence_index.jsonl'
        index.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in f.index),encoding='utf-8')
        p=f.batch/'summary.json'; j=json.loads(p.read_text()); j['index_sha256']=c.sha(index); j['indexed_images']=len(f.index); c.write_json(p,j)
        original=c.sha(index)
        f.run_pilot(); l=f.base/'loc'; v=f.base/'validation'; loc.independent_screen(f.batch,l,v,f.encoder,limit=1)
        result=bulk.run(f.batch,l,v,f.base/'bulk',f.encoder,limit=0)
        self.assertEqual(result['attempted_total'],3); self.assertEqual(c.sha(index),original)

    def test_bad_scores(self):
        for values in ([[float('nan')]*8], [[2.]*8], [[0.]*7]):
            with self.assertRaises(ValueError):bulk.validated_scores(values,1)

    def test_audit_tracked_untracked_and_secret_exclusion(self):
        root=self.base/'repo';root.mkdir();subprocess.run(['git','init','-q',str(root)],check=True)
        subprocess.run(['git','-C',str(root),'-c','user.name=Test','-c','user.email=test@example.invalid','commit','--allow-empty','-qm','init'],check=True)
        j=root/'pictoglyphapi/src/main/java/Example.java';j.parent.mkdir(parents=True);j.write_text('@RestController\nclass Example {\n@GetMapping("/test")\nvoid example() {}\n}')
        p=root/'pictoglyphml/service/app.py';p.parent.mkdir(parents=True);p.write_text('@router.post("/predict")\ndef predict(): pass\n')
        (p.parent/'.env').write_text('secret-value')
        r=audit.inspect(root,self.base/'report');self.assertEqual(r['counts']['routes'],2);self.assertEqual(r['counts']['sources'],2);self.assertNotIn('secret-value',(self.base/'report/index.html').read_text())

    def test_demo_crop_and_provenance(self):
        source=self.base/'images'/'sample.png';source.parent.mkdir();Image.new('RGB',(50,50),'white').save(source)
        with self.assertRaises(ValueError):demo.checked_crop(source,(0,0,51,50))
        class Retrieval:
            profile={'model':'synthetic'}
            def __call__(self,images):return [[{'symbol':'Egyptian hieroglyphs::G17','cosine':.5}]]
        r=demo.demonstrate(source,(5,5,30,30),'Tester','Synthetic fixture',self.base/'demo',Retrieval(),'test')
        self.assertEqual(r['bbox'],[5,5,30,30]);self.assertFalse(r['canonical_observation']);self.assertFalse(r['training_approved']);self.assertEqual(c.sha(self.base/'demo/crop.png'),r['crop_sha256'])


if __name__=='__main__':unittest.main()
