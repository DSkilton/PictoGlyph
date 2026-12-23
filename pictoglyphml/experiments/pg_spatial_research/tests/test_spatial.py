import csv
import importlib.util
import io
import json
import sqlite3
import tempfile
import unittest
import zipfile
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from pictoglyphml.experiments.pg_extended_research.common import sha
from pictoglyphml.experiments.pg_spatial_research import library, nca, catmus_review


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def pixels(seed):
    f=io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0,255,(24,24),dtype=np.uint8)).save(f,format='PNG')
    return f.getvalue()


class LibraryTests(unittest.TestCase):
    def test_index_and_qa(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=root/'data';data.mkdir()
            items=[]
            def row(path,member,content,status='hashed_image'):
                digest=hashlib.sha256(content).hexdigest()
                items.append(dict(collection='fixture',path=path,member=member,kind='image',bytes=len(content),status=status,sha256=digest,indexed_profiles=''))
                return digest
            plain=pixels(1);(data/'one.png').write_bytes(plain);row('one.png','',plain)
            (data/'alias.png').write_bytes(plain);row('alias.png','',plain)
            other=pixels(2)
            with zipfile.ZipFile(data/'x.zip','w') as z:
                z.writestr('glyph.png',other)
            row('x.zip','glyph.png',other)
            third=pixels(3)
            with tarfile.open(data/'x.tar.gz','w:gz') as t:
                info=tarfile.TarInfo('glyph.png');info.size=len(third);t.addfile(info,io.BytesIO(third))
            row('x.tar.gz','glyph.png',third)
            protected=pixels(4);(data/'protected.png').write_bytes(protected);blocked=row('protected.png','',protected)
            duplicate=pixels(5);(data/'hidden.png').write_bytes(duplicate);row('hidden.png','',duplicate)
            row('container.zip','test/hidden.png',duplicate)
            (data/'changed.png').write_bytes(pixels(9));row('changed.png','',pixels(6))
            original=root/'original';original.mkdir()
            inv=original/'inventory.csv';write_csv(inv,items)
            prot=root/'protected.csv';write_csv(prot,[{'sha256':blocked}])
            out=root/'index'
            args=SimpleNamespace(output=out,data_root=data,inventory=inv,inventory_sha256=sha(inv),protected=[(prot,sha(prot))],source_review=None,protected_jsonl=[],resume=False)
            library.create(args)
            summary=json.loads((out/'summary.json').read_text())
            self.assertEqual(summary['unique_unprotected_candidates'],4)
            self.assertEqual(summary['training_approved'],0)
            args.resume=True;library.create(args)
            library.qa(SimpleNamespace(output=out,limit=2))
            library.qa(SimpleNamespace(output=out,limit=None))
            summary=json.loads((out/'summary.json').read_text())
            self.assertEqual(summary['qa'],{'HASH_MISMATCH':1,'PASS':3})
            self.assertEqual(summary['training_approved'],0)


class ReviewTests(unittest.TestCase):
    def test_pending_review_cannot_approve(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);staged=root/'stage';staged.mkdir()
            image=staged/'image.png';image.write_bytes(pixels(1))
            manifest=staged/'manifest-staged.csv'
            rows=[dict(id='line1',group='g',image_path='image.png',sha256=sha(image),partition='train',
                       original_partition='train',publisher_gen_split='train',layout_region='MainZone',training_approved='false',source_reference='https://example.test/paris')]
            write_csv(manifest,rows)
            (staged/'staging.json').write_text(json.dumps({'manifest_sha256':sha(manifest),'source':{'kind':'catmus','publisher_test_used':False}}))
            prot=root/'protected.csv';write_csv(prot,[{'id':'other','group':'other','sha256':'a'*64}])
            inv=root/'inventory.csv';write_csv(inv,[{'sha256':'b'*64}])
            review=root/'review'
            catmus_review.audit(SimpleNamespace(staged=staged,output=review,protected=[(prot,sha(prot))],protected_jsonl=[],inventory=inv,inventory_sha256=sha(inv)))
            self.assertEqual(json.loads((review/'audit.json').read_text())['exact_overlaps'],[])
            with self.assertRaisesRegex(ValueError,'Pending rights'):
                catmus_review.release(SimpleNamespace(review=review,reviewer='Duncan',output=root/'approved'))
            rows[0].pop('publisher_gen_split')
            write_csv(manifest,rows)
            (staged/'staging.json').write_text(json.dumps({'manifest_sha256':sha(manifest),'source':{'kind':'catmus','publisher_test_used':False}}))
            with self.assertRaisesRegex(ValueError,'both publisher training split'):
                catmus_review.audit(SimpleNamespace(staged=staged,output=root/'legacy-review',protected=[(prot,sha(prot))],protected_jsonl=[],inventory=inv,inventory_sha256=sha(inv)))


def release(root):
    data=root/'images';data.mkdir();release=root/'release';release.mkdir()
    rows=[]
    for i in range(9):
        name=f'{i}.png';(data/name).write_bytes(pixels(i))
        rows.append(dict(id=str(i),image_path=name,group=f'g{i}',label=str(i%2),sha256=sha(data/name),
                         partition='train' if i<6 else ('validation' if i<8 else 'test'),training_approved='true'))
    (data/'8.png').unlink()
    manifest=release/'manifest.csv';write_csv(manifest,rows)
    lock=root/'gpu.lock';lock.touch()
    return data,manifest,lock


class QueueTests(unittest.TestCase):
    def test_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);images,manifest,lock=release(root)
            args=SimpleNamespace(command='plan',output=root/'queue',manifest=manifest,release_sha256=sha(manifest),
                 image_root=images,gpu_lock=lock,max_train=6,max_validation=2,size=32,epochs=1,patience=1,
                 batch_size=2,workers=0,cpu_threads=1)
            nca.plan(args)
            payload=json.loads((args.output/'plan.json').read_text())
            self.assertEqual(len(payload['jobs']),12)
            self.assertEqual(payload['reserved_excluded'],1)
            self.assertEqual(nca.status(args.output)['counts'],{'PENDING':12})
            cohort=json.loads((args.output/'cohort.json').read_text())
            self.assertEqual(len(cohort['validation']),2)


@unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch unavailable')
class TorchTests(unittest.TestCase):
    def test_grid_and_cnn_gradients_and_visible_pixels(self):
        import torch
        from pictoglyphml.experiments.pg_spatial_research.models import GridRestorer,ConvRestorer,composite
        from pictoglyphml.experiments.pg_spatial_research.restore import damaged
        torch.set_num_threads(1)
        target=torch.rand(2,1,24,24);ids=torch.tensor([1,2])
        known,mask=damaged(target,ids,17,.4)
        _,other_mask=damaged(target,ids,17,.4)
        self.assertTrue(torch.equal(mask,other_mask))
        for model in (GridRestorer(stochastic=True),GridRestorer(stochastic=False),ConvRestorer()):
            logits=model(known,mask,steps=4,generator=torch.Generator().manual_seed(17))
            result=composite(logits,known,mask)
            self.assertTrue(torch.equal(result*(1-mask),known))
            ((result-target)**2).mean().backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters()))

    def test_restore_queue_smoke(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);images,manifest,lock=release(root)
            args=SimpleNamespace(command='plan',output=root/'queue',manifest=manifest,release_sha256=sha(manifest),
                 image_root=images,gpu_lock=lock,max_train=6,max_validation=2,size=32,epochs=1,patience=1,
                 batch_size=2,workers=0,cpu_threads=1)
            nca.plan(args)
            nca.run(SimpleNamespace(output=args.output,device='cpu',limit=1,after_queue=None))
            self.assertEqual(nca.status(args.output)['counts'],{'COMPLETED':1,'PENDING':11})


if __name__=='__main__':
    unittest.main()
