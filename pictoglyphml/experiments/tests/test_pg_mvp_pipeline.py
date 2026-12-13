import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from pictoglyphml.experiments import pg_mvp_pipeline as p
from pictoglyphml.experiments import pg_eligible_embedding_queue as q
from pictoglyphml.experiments import pg_multiscript_explorer as ex


def png(n):
    f=io.BytesIO();Image.new('RGB',(8,8),(n,n,n)).save(f,format='PNG');return f.getvalue()


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name);self.root=self.base/'data';self.root.mkdir();self.exp=self.base/'runs';self.exp.mkdir()

    def test_inventory_reserved_and_duplicate(self):
        data=png(8);(self.root/'a.png').write_bytes(data)
        with zipfile.ZipFile(self.root/'samples.zip','w') as z:
            z.writestr('train/a.png',data);z.writestr('test/a.png',png(1));z.writestr('nested.zip',b'not inspected')
        result=p.audit(self.root,self.exp,self.base/'audit',hash_images=True)
        self.assertEqual(result['counts']['hashed_image'],2);self.assertEqual(result['unique_hashed_images'],1);self.assertEqual(result['counts']['reserved_image'],1);self.assertEqual(result['counts']['nested_or_unsupported_pending'],1)
        self.assertEqual(result['hashed_subset_coverage'],0)

    def test_source_permission_fingerprint(self):
        path=self.root/'sample.png';path.write_bytes(png(9));entry={'decision':'APPROVED_LOCAL','collection':'example','path':'sample.png','sha256':ex.digest(path),'licence':'CC BY 4.0','source_url':'https://example.com/source','attribution':'fixture author','approved_by':'fixture reviewer'}
        self.assertTrue(p.verified_entry(entry,self.root));path.write_bytes(png(10))
        with self.assertRaises(ValueError):p.verified_entry(entry,self.root)
        entry['decision']='PENDING';self.assertFalse(p.verified_entry(entry,self.root))

    def test_join_manifest_rejects_changed_file(self):
        manifest=self.base/'manifest.json';reviews=self.base/'reviews.json';record={'record_id':'r','collection':'example','width':4,'height':4,'path':'example.png','image_sha256':'a'*64};p.write(manifest,{'status':'REVIEW_QUEUE_NOT_TRAINING','records':[record]});p.write(reviews,{'manifestSha256':ex.digest(manifest),'reviews':[{'recordId':'r','decision':'SINGLE_SIGN','geometry':{'x':0,'y':0,'width':4,'height':4}}]})
        self.assertEqual(len(p.joined(manifest,reviews)[1]),1);manifest.write_text('{}')
        with self.assertRaises(ValueError):p.joined(manifest,reviews)

    def test_retrieval_requires_group_disjoint_positives(self):
        def row(i,doc,label):return {'id':i,'source_id':'exploratory-mmm-egyptian-reference','crop_sha256':f'{i:064x}','metadata_assertions':[{'field':k,'value':v,'scope':'SOURCE_RECORD','status':'SOURCE_RECORDED'} for k,v in [('gardiner_label',label),('source_document',doc)]]}
        rows=[row(1,'a','A1'),row(2,'b','A1'),row(3,'c','A2')];vectors=np.array([[1,0],[1,0],[0,1]])
        report=p.retrieval_baseline(rows,{'visual':vectors});self.assertEqual(report['queries'],2);self.assertEqual(report['unsupported_queries'],1);self.assertEqual(report['metrics']['visual']['mrr'],1)
        self.assertEqual(p.retrieval_baseline(rows[:1],{'visual':vectors[:1]})['status'],'BLOCKED_NO_GROUP_DISJOINT_LABELLED_POSITIVES')

    def test_queue_resume_no_duplicate_inference(self):
        path=self.root/'archive.zip';data=[png(i) for i in (10,20,30,40)]
        with zipfile.ZipFile(path,'w') as z:
            for i,b in enumerate(data[:3]):z.writestr(f'train/{i}.png',b)
            z.writestr('test/0.png',data[3])
        registry=self.base/'rights.json';p.write(registry,{'entries':[{'decision':'APPROVED_LOCAL','collection':'example','path':'archive.zip','sha256':ex.digest(path),'licence':'CC BY 4.0','source_url':'https://example.com/source','attribution':'fixture author','approved_by':'fixture reviewer'}]})
        profile={k:'fixture' for k in ex.PROFILE_FIELDS};profile.update(model=ex.MODEL,revision=ex.REVISION,encoder_sha256='a'*64)
        output=self.exp/'queue';calls=[]
        def encoder(images):
            calls.extend(images);v=np.zeros((len(images),768),np.float32);v[:,0]=1;return v
        with patch('pictoglyphml.experiments.pg_multiscript_archives.base.excluded_hashes',return_value=(set(),{})),patch.object(p,'known_hashes',return_value=({}, {},0)):
            first=q.run(self.root,self.exp,self.base/'cache',registry,output,encoder,profile,limit=2,batch_size=1)
            second=q.run(self.root,self.exp,self.base/'cache',registry,output,encoder,profile,limit=2,batch_size=1)
        self.assertEqual(first['records'],2);self.assertEqual(second['records'],3);self.assertEqual(len(calls),3)


if __name__=='__main__':unittest.main()
