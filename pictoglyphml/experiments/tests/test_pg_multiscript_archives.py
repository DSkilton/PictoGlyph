import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from pictoglyphml.experiments import pg_multiscript_archives as a


def image_bytes(colour):
    out=io.BytesIO(); Image.new('RGB',(12,12),colour).save(out,format='PNG'); return out.getvalue()


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.root=Path(t.name)/'data'; self.root.mkdir(); self.output=Path(t.name)/'out'

    def path(self, collection, name):
        p=self.root/'overnight-images-batch2'/collection/name; p.parent.mkdir(parents=True,exist_ok=True); return p

    def encode(self, images):
        return np.tile(np.asarray([[1,0,0]],dtype=np.float32),(len(images),1))

    def run_case(self,**kwargs):
        return a.run(self.root,self.output,kwargs.pop('encoder',self.encode),{'fixture':True},kwargs.pop('forbidden',set()),{},**kwargs)

    def test_zip_members_partition_and_safety(self):
        p=self.path('banglalekha','data.zip')
        with zipfile.ZipFile(p,'w') as z:
            for name,colour in [('train/a.png','red'),('test/b.png','blue'),('../escape.png','yellow'),('unknown/c.png','green'),('validation_01.png','white')]: z.writestr(name,image_bytes(colour))
        result=self.run_case(); self.assertEqual(result['records'],2); self.assertEqual(result['issue_counts']['EXCLUDED_RESERVED_MEMBER'],2)
        records=[json.loads(x) for x in (self.output/'observations.jsonl').read_text().splitlines()]; self.assertEqual({x['source_partition'] for x in records},{'train','unassigned'}); self.assertTrue(all(x['partition']=='unassigned' and not x['training_approved'] for x in records)); self.assertEqual({x['archive_member_or_row'] for x in records},{'train/a.png','unknown/c.png'}); self.assertFalse((p.parent/'escape.png').exists())

    def test_tar_stream_and_exact_hash_exclusion(self):
        p=self.path('classical-hiragana','data.tar.gz')
        red=image_bytes('red')
        with tarfile.open(p,'w:gz') as t:
            for name,data in [('train/a.png',red),('train/b.png',image_bytes('green')),('test/c.png',image_bytes('blue'))]:
                info=tarfile.TarInfo(name); info.size=len(data); t.addfile(info,io.BytesIO(data))
        result=self.run_case(forbidden={hashlib.sha256(red).hexdigest()}); self.assertEqual(result['records'],1); self.assertEqual(result['issue_counts']['EXCLUDED_OR_DUPLICATE_BYTES'],1)

    def test_resume_and_changed_protocol(self):
        self.path('hhd-ethiopic','a.png').write_bytes(image_bytes('red'))
        self.assertEqual(self.run_case()['records'],1)
        def fail(images): raise AssertionError('re-encoded')
        self.assertEqual(self.run_case(encoder=fail)['records'],1)
        with self.assertRaisesRegex(ValueError,'Resume protocol changed'): self.run_case(seed=2027)

    def test_model_error_is_not_swallowed(self):
        self.path('hhd-ethiopic','a.png').write_bytes(image_bytes('red'))
        def fail(images): raise ValueError('encoder failed')
        with self.assertRaisesRegex(ValueError,'encoder failed'): self.run_case(encoder=fail)

    def test_limit_and_duplicate(self):
        p=self.path('nvidia-synthetic-control','ja/train/shard.zip')
        with zipfile.ZipFile(p,'w') as z:
            for i,colour in enumerate(['red','red','green','blue']): z.writestr(f'{i}.png',image_bytes(colour))
        result=self.run_case(per_group=2); self.assertEqual(result['records'],2); self.assertEqual(result['groups'],{'nvidia-synthetic-control:ja':2}); self.assertEqual(np.load(self.output/'embeddings.npz')['vectors'].shape,(2,3))

    def test_unsupported_inventory(self):
        self.path('devanagari-uci','data.csv').write_text('pixels,label\n')
        rows,coverage=a.inventory(self.root,{'devanagari-uci'}); self.assertEqual(rows,[]); self.assertEqual(coverage[0]['unsupported_csv'],1)

    def test_inventory_skips_symlinks_and_preserves_order(self):
        first = self.path('banglalekha','a/z.png'); first.write_bytes(image_bytes('red'))
        second = self.path('banglalekha','a.png'); second.write_bytes(image_bytes('green'))
        self.path('banglalekha','test/a.png').write_bytes(image_bytes('blue'))
        self.path('banglalekha','.hidden/a.png').write_bytes(image_bytes('yellow'))
        outside = self.root.parent/'outside'; outside.mkdir()
        (outside/'external.png').write_bytes(image_bytes('white'))
        self.path('banglalekha','linked.png').symlink_to(first)
        self.path('banglalekha','external').symlink_to(outside, target_is_directory=True)
        rows, coverage = a.inventory(self.root, {'banglalekha'})
        self.assertEqual([r['relative'] for r in rows], ['a/z.png','a.png'])
        self.assertEqual(coverage[0]['excluded_reserved_files'],1)
        self.assertEqual(rows[0]['size'],first.stat().st_size)
        self.assertEqual(rows[0]['mtime_ns'],first.stat().st_mtime_ns)

    def test_inventory_does_not_resolve_each_file(self):
        for i in range(30):
            self.path('banglalekha',f'{i:03}.png').write_bytes(image_bytes('red'))
        calls = []
        original = Path.resolve
        def tracked(path,*args,**kwargs):
            calls.append(path)
            return original(path,*args,**kwargs)
        with patch.object(Path,'resolve',tracked):
            rows,_ = a.inventory(self.root, {'banglalekha'})
        self.assertEqual(len(rows),30)
        self.assertEqual(calls,[self.root,self.root/'overnight-images-batch2'/'banglalekha'])

    def test_linked_collection_parent_is_rejected(self):
        outside = self.root.parent/'outside'; outside.mkdir()
        (outside/'banglalekha').mkdir()
        (outside/'banglalekha'/'a.png').write_bytes(image_bytes('red'))
        (self.root/'overnight-images-batch2').symlink_to(outside,target_is_directory=True)
        rows,_ = a.inventory(self.root, {'banglalekha'})
        self.assertEqual(rows,[])

    def test_ethiopic_nested_train_only(self):
        def inner(entries):
            data = io.BytesIO()
            with zipfile.ZipFile(data,'w') as z:
                for name,colour in entries: z.writestr(name,image_bytes(colour))
            return data.getvalue()
        path = self.path('hhd-ethiopic','hhd-Ethiopic.zip')
        with zipfile.ZipFile(path,'w') as z:
            z.writestr('hhd-Ethiopic/train.zip',inner([('a.png','red'),('test/b.png','blue'),('../escape.png','white'),('c.png','green')]))
            z.writestr('hhd-Ethiopic/test.zip',inner([('a.png','yellow')]))
            z.writestr('other.zip',inner([('a.png','black')]))
        result=self.run_case(selected=['hhd-ethiopic']); self.assertEqual(result['records'],2)
        records=[json.loads(line) for line in (self.output/'observations.jsonl').read_text().splitlines()]
        self.assertTrue(all(r['source_partition']=='train' and r['partition']=='unassigned' and not r['training_approved'] for r in records))
        self.assertEqual({r['source_row_metadata']['nested_image_member'] for r in records},{'a.png','c.png'})
        self.assertEqual(result['issue_counts']['EXCLUDED_RESERVED_MEMBER'],2)
        self.assertEqual(result['issue_counts']['NESTED_CONTAINER_UNSUPPORTED'],1)

    def test_nested_limit(self):
        path=self.path('hhd-ethiopic','data.zip')
        with zipfile.ZipFile(path,'w') as z: z.writestr('train.zip',b'large')
        with patch.object(a,'MAX_NESTED_ZIP_BYTES',2):
            result=self.run_case(selected=['hhd-ethiopic'])
        self.assertEqual(result['records'],0)
        self.assertEqual(result['issue_counts']['NESTED_CONTAINER_BYTE_LIMIT'],1)

    def test_safe_member_names(self):
        for x in ('../a.png','/a.png','C:/a.png','__MACOSX/a.png','x/../a.png','x\\..\\a.png'): self.assertFalse(a.permitted(x))
        self.assertTrue(a.permitted('train/A/1.png'))


if __name__=='__main__': unittest.main()
