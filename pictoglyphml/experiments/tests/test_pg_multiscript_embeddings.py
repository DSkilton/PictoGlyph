import hashlib
import importlib.util
import io
import json
import tempfile
import sys
import types
from unittest.mock import patch
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pictoglyphml.experiments import pg_multiscript_embeddings as m


class MultiscriptTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup); self.base=Path(tmp.name); self.root=self.base/'data'; self.root.mkdir()

    def image(self,relative,color):
        p=self.root/relative; p.parent.mkdir(parents=True,exist_ok=True); Image.new('RGB',(16,16),color).save(p); return p

    def encoder(self,images):
        return np.tile(np.array([[1,0,0]],np.float32),(len(images),1))

    def test_source_codes_and_partitions(self):
        x=m.source_info('catmus-modern',Path('data/train/L<fra>.C<19>.T<handwritten>.name.parquet'))
        self.assertEqual((x['source_language_code'],x['source_century_code'],x['source_partition']),('fra','19','train'))
        self.assertEqual(m.source_info('catmus-medieval',Path('train/L-Mid_Dut.C-14.S-Tex.name.parquet'))['source_language_code'],'Mid_Dut')
        self.assertEqual(m.source_info('nvidia-synthetic-control',Path('ja/test/1.png'))['source_partition'],'reserved')
        self.assertEqual(m.source_info('banglalekha',Path('1.png'))['source_language_code'],'')

    def test_exclusions_and_resume(self):
        a=self.image('overnight-images-batch2/banglalekha/train/a.png','red'); self.image('overnight-images-batch2/banglalekha/train/duplicate.png','red')
        b=self.image('overnight-images-batch2/banglalekha/train/b.png','blue'); self.image('overnight-images-batch2/banglalekha/test/c.png','green')
        self.image('overnight-images-batch2/nvidia-synthetic-control/ja/train/d.png','yellow'); self.image('overnight-images-batch2/urdu-handwriting/unknown.png','black')
        forbidden={hashlib.sha256(b.read_bytes()).hexdigest()}
        output=self.base/'output'; kwargs=dict(root=self.root,output=output,profile={'fake':True},forbidden=forbidden,fingerprints={},per_group=4,batch_size=2)
        result=m.run(encoder=self.encoder,**kwargs); self.assertEqual(result['records'],2); self.assertEqual(result['groups'],{'banglalekha:unspecified':1,'nvidia-synthetic-control:ja':1}); self.assertFalse(result['training_approved'])
        data=np.load(output/'embeddings.npz'); self.assertEqual(data['vectors'].shape,(2,3)); self.assertEqual(len(data['record_ids']),2)
        def fail(images): raise AssertionError('resume rescored images')
        self.assertEqual(m.run(encoder=fail,**kwargs)['records'],2)
        with self.assertRaises(ValueError):m.run(encoder=self.encoder,**{**kwargs,'seed':999})

    def test_model_failure_is_not_a_reader_issue(self):
        self.image('overnight-images-batch2/banglalekha/train/a.png','red')
        def broken(images):raise ValueError('Model failure')
        with self.assertRaisesRegex(ValueError,'Model failure'):m.run(self.root,self.base/'out',broken,{},set(),{},batch_size=1)

    def test_catmus_im_schema_and_reserved_metadata(self):
        data=io.BytesIO(); Image.new('RGB',(10,10),'white').save(data,format='PNG')
        path=self.root/'overnight-images-batch2/catmus-medieval/train/L-Fre.C-15.S-Cur.sample.parquet'
        path.parent.mkdir(parents=True); path.write_bytes(b'fake parquet container')
        rows=[{'im':{'bytes':data.getvalue()},'language':'French','gen_split':'test','century':15}, {'im':{'bytes':data.getvalue()},'language':'French','gen_split':'train','century':15}]
        pa=types.ModuleType('pyarrow'); pq=types.ModuleType('pyarrow.parquet'); pa.parquet=pq
        class FakeParquet:
            schema_arrow=types.SimpleNamespace(names=['im','language','gen_split','century'])
            def iter_batches(self,batch_size,columns):
                yield types.SimpleNamespace(to_pylist=lambda:[{k:r[k] for k in columns} for r in rows])
        pq.ParquetFile=lambda path:FakeParquet()
        with patch.dict(sys.modules,{'pyarrow':pa,'pyarrow.parquet':pq}):
            out=self.base/'catmus'; result=m.run(self.root,out,self.encoder,{},set(),{},per_group=2)
        self.assertEqual(result['records'],1)
        self.assertEqual(result['issue_counts'],{'EXCLUDED_RESERVED_ROW_METADATA':1})
        record=json.loads((out/'observations.jsonl').read_text()); self.assertEqual(record['row_index'],1)
        self.assertEqual(record['source_row_metadata']['language'],'French'); self.assertEqual(record['content_granularity'],'SOURCE_TEXT_LINE_UNVERIFIED')

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'),'optional pyarrow not installed')
    def test_embedded_parquet(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        path=self.base/'sample.parquet'; data=io.BytesIO(); Image.new('RGB',(10,10),'white').save(data,format='PNG')
        pq.write_table(pa.table({'im':[{'bytes':data.getvalue(),'path':'example.png'},{'bytes':None,'path':'external.png'}]}),path)
        rows=list(m.parquet_rows(path,2)); self.assertEqual(rows[0][1],data.getvalue()); self.assertIsNone(rows[1][1])


if __name__=='__main__':unittest.main()
