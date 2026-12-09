import csv
from contextlib import closing
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw

from pictoglyphml.experiments import pg_image_augmentation as a
from pictoglyphml.experiments import pg_research_common as c
from pictoglyphml.experiments import pg_symbol_sets as h


def fake_encoder(images):
    features = []
    for image in images:
        im = np.asarray(image, dtype=np.float32) / 255
        mask = 1 - im.mean(2)
        yy, xx = np.indices(mask.shape)
        features.append([1, mask.mean(), (mask*xx).mean()/image.width, (mask*yy).mean()/image.height, image.width/100, image.height/100])
    return a.normalise(features)


def fixture(root):
    images = root / 'images'; images.mkdir()
    cache = root / 'cache'; cache.mkdir()
    rows, records = [], []
    for part, num in [('reference',3), ('validation',1), ('test',1)]:
        for d in range(num):
            for cls in range(2):
                doc = f'{part}-{d}'
                name = f'{doc}-{cls}.png'
                im = Image.new('RGB', (40,40), 'white'); draw = ImageDraw.Draw(im)
                draw.rectangle((8+d, 10+cls*7, 19+d, 27+cls*3), fill='black')
                draw.point((20+d, 29), fill=(0, 10+len(rows), 0))
                im.save(images/name); checksum=c.sha(images/name)
                rows.append(dict(sha256=checksum, source_document=doc, document_component=doc, partition=part, benchmark_status='ELIGIBLE', gardiner_label=f'G{cls}', style=['ABD','BIO','DEN'][d%3], relative_path=name))
                if part != 'test': records.append((checksum, 'rgb', 6, fake_encoder([im])[0].astype('<f4').tobytes()))
    with (cache/'split.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    profile={'split_sha256':c.sha(cache/'split.csv'),'model':'synthetic','revision':'test'}
    key=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()
    (cache/'embedding_profile.json').write_text(json.dumps(dict(profile,profile_sha256=key)))
    with closing(sqlite3.connect(cache/'embeddings.sqlite3')) as conn, conn:
        conn.execute('CREATE TABLE vectors(profile TEXT,checksum TEXT,variant TEXT,dimension INTEGER,vector BLOB)')
        conn.executemany('INSERT INTO vectors VALUES (?,?,?,?,?)',[(key,*row) for row in records])
    return cache,images,rows


class AugmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads(); torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.cache,self.images,self.rows=fixture(self.root)
        self.data=c.load(SimpleNamespace(cache=self.cache,dataset=None,device='cpu'))
        self.out=self.root/'out'; self.out.mkdir()

    def tearDown(self): self.tmp.cleanup()

    def test_views_preserve_pixels_and_are_deterministic(self):
        im=Image.new('RGB',(60,60),'white'); ImageDraw.Draw(im).rectangle((15,15,40,40),fill='black')
        views=a.augmentation_views(im)
        self.assertEqual(len(views),4)
        self.assertEqual([v[3] for v in views],[v[3] for v in a.augmentation_views(im)])
        for name,view,params,digest in views:
            self.assertEqual(np.sum(np.asarray(view)==0),np.sum(np.asarray(im)==0))
            if name.startswith('shift'):
                l,t,_,_=params['padding_ltrb']; self.assertEqual(view.crop((l,t,l+im.width,t+im.height)).tobytes(),im.tobytes())

    def test_tight_border_and_small_glyphs(self):
        im=Image.new('RGB',(60,60),'white'); ImageDraw.Draw(im).rectangle((0,0,3,59),fill='black')
        self.assertTrue(all(v[0].startswith('shift') for v in a.augmentation_views(im)))
        self.assertEqual(a.augmentation_views(Image.new('RGB',(3,7))),[])

    def test_locator_guards_partitions_and_checksums(self):
        locator=a.SourceLocator(self.images)
        with self.assertRaisesRegex(ValueError,'Only reference'): locator.locate(next(r for r in self.rows if r['partition']=='test'))
        with self.assertRaisesRegex(ValueError,'Unsafe'): locator.locate(dict(self.rows[0],relative_path='../unsafe.png'))
        with self.assertRaisesRegex(ValueError,'checksum-matched'): locator.locate(dict(self.rows[0],sha256='0'*64))
        self.assertEqual(locator.locate(self.rows[0]),self.images/self.rows[0]['relative_path'])

    def test_frozen_encoder_explicit_rgb_channels_first(self):
        images = [Image.new('RGB', (19, 63), (12, 34, 56)), Image.new('L', (3, 7), 90), Image.new('RGBA', (8, 3), (1, 2, 3, 255))]
        expected = [np.asarray(im.convert('RGB')) for im in images]
        def processor(*, images, return_tensors, input_data_format):
            self.assertEqual(return_tensors, 'pt')
            self.assertEqual(input_data_format, 'channels_first')
            features = []
            for tensor, rgb in zip(images, expected, strict=True):
                self.assertEqual(tensor.dtype, torch.uint8)
                self.assertTrue(tensor.is_contiguous())
                self.assertEqual(tuple(tensor.shape), (3, *rgb.shape[:2]))
                np.testing.assert_array_equal(tensor.permute(1, 2, 0).numpy(), rgb)
                normalised = (tensor.float() / 255 - torch.full((3, 1, 1), .5)) / .5
                features.append(normalised.mean(dim=(1, 2)))
            return {'pixel_values': torch.stack(features)}
        encoder = a.FrozenImageEncoder.__new__(a.FrozenImageEncoder)
        encoder.device = torch.device('cpu')
        encoder.processor = processor
        encoder.model = SimpleNamespace(get_image_features=lambda pixel_values: SimpleNamespace(pooler_output=pixel_values))
        result = encoder(images)
        self.assertEqual(result.shape, (3, 3))
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), np.ones(3), atol=1e-6)

    def test_cache_mismatch_stops(self):
        with self.assertRaisesRegex(ValueError,'disagrees'):
            a.build_views(self.data,a.SourceLocator(self.images),lambda images: -fake_encoder(images),self.out,batch_size=4)
        self.assertFalse((self.out/'occurrence_vectors.npz').exists())

    def test_end_to_end_pooled_flat_and_provenance(self):
        before=self.data.x.clone(); metadata=self.data.m.clone(); source_hash=c.sha(self.cache/'embeddings.sqlite3')
        pooled,sums,audit=a.build_views(self.data,a.SourceLocator(self.images),fake_encoder,self.out,batch_size=7,save_images=True,previews=2)
        self.assertEqual(audit['reference_parents'],6); self.assertEqual(audit['synthetic_views'],24)
        torch.testing.assert_close(pooled[6:],before[6:],rtol=0,atol=0); torch.testing.assert_close(self.data.m,metadata,rtol=0,atol=0)
        torch.testing.assert_close(self.data.x,before,rtol=0,atol=0)
        torch.testing.assert_close(pooled[:6],torch.nn.functional.normalize(sums[:6],dim=1))
        views=[json.loads(l) for l in (self.out/'augmentation_manifest.jsonl').read_text().splitlines()]
        for v in views:
            parent=self.data.rows[v['parent_row']]
            self.assertEqual(v['partition'],'reference'); self.assertEqual(v['parent_sha256'],parent['sha256']); self.assertEqual(v['metadata']['style'],parent['style'])
            self.assertEqual(c.sha(self.out/v['saved_image']),v['png_sha256'])
        result=a.evaluate(self.data,pooled,sums,SimpleNamespace(output=self.out,hierarchy=None,support_counts=[1,3],seeds=[17]))
        self.assertEqual(set(result['aggregate']),{'raw_original','raw_pooled','raw_flat_views'})
        with np.load(self.out/'seed-17'/'raw_pooled'/'support-3'/'symbol_embeddings.npz') as p, np.load(self.out/'seed-17'/'raw_original'/'support-3'/'symbol_embeddings.npz') as q:
            np.testing.assert_array_equal(p['support_rows'],q['support_rows']); self.assertTrue((p['support_rows']<6).all())
        self.assertEqual(c.sha(self.cache/'embeddings.sqlite3'),source_hash)

    def test_frozen_checkpoint_comparison(self):
        hierarchy=self.root/'hierarchy'; hierarchy.mkdir(); seed=hierarchy/'seed-17'; seed.mkdir()
        c.write_json(hierarchy/'hierarchy_configuration.json',{'input_matrix_sha256':{'visual_float32':a.matrix_hash(self.data.x),'metadata_float32':a.matrix_hash(self.data.m)},'metadata_arms_enabled':True})
        with (hierarchy/'occurrence_index.jsonl').open('w') as f:
            for i,row in enumerate(self.data.rows): f.write(json.dumps(dict(row,row=i,symbol=self.data.labels[i]))+'\n')
        a.verify_hierarchy(self.data,hierarchy)
        args=SimpleNamespace(occurrence_epochs=1,embedding_dimension=8,lr=.001,batch_size=3,metadata_dropout=.15)
        for arm in ('visual','fused'): h.encode_occurrences(self.data,args,17,arm,seed/f'occurrence_{arm}')
        pooled,sums,_=a.build_views(self.data,a.SourceLocator(self.images),fake_encoder,self.out,batch_size=7,previews=0)
        result=a.evaluate(self.data,pooled,sums,SimpleNamespace(output=self.out,hierarchy=hierarchy,support_counts=[1,3],seeds=[17],batch_size=3))
        self.assertIn('learned_fused_pooled',result['aggregate']); self.assertIn('learned_visual_original',result['aggregate'])
        for arm in ('visual','fused'):
            p=self.out/'seed-17'/f'learned_{arm}_pooled'/'occurrence_embeddings.npz'; q=self.out/'seed-17'/f'learned_{arm}_original'/'occurrence_embeddings.npz'
            with np.load(p) as x,np.load(q) as y: np.testing.assert_array_equal(x['vectors'][6:],y['vectors'][6:])
        self.data.m[0,0]=99
        with self.assertRaisesRegex(ValueError,'matrices differ'): a.verify_hierarchy(self.data,hierarchy)


if __name__=='__main__': unittest.main()
