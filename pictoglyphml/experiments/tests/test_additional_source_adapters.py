"""Test source-card parsing, exact source labels, filename mapping and evidence separation."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from pictoglyphml.experiments import sigla_sign_catalogue as sigla, paleo_hebrew_adapter as paleo, egyptian_segmentation_adapter as egypt, multiscript_catalogue as multi, multiscript_sign_coverage as coverage, egyptian_polygon_review as review
from pictoglyphml.datasets.acquisition import downloaded_archive_intake as intake
from pictoglyphml.experiments.inventory_common import digest


class AdditionalSourceTests(unittest.TestCase):
    def test_sigla_card(self):
        cat,obs,issues=sigla.stage('<div class="flex-table-item"><span class="signnumber">AB 01</span><img class="sign-image-big" src="signs/1.png"><span class="unsure-reading">a</span></div>')
        self.assertEqual(cat[0]['sign_id'],'AB 01');self.assertEqual(obs[0]['drawing_url'],'https://sigla.phis.me/signs/1.png');self.assertFalse(issues);self.assertIsNone(obs[0]['image_sha256'])

    def test_sigla_invalid_reference(self):
        cat,obs,issues=sigla.stage('<div class="flex-table-item"><span class="signnumber">A</span><img class="sign-image-big" src="https://other.example/a.png"></div>')
        self.assertIsNone(obs[0]['drawing_url']);self.assertTrue(issues)

    def test_paleo_metadata_and_overlap(self):
        row=dict(uid='a',row_id='1',split='train',file_name='a.jpg',source_url='https://example.org/a.jpg',image_sha256='a'*64,width=10,height=10,gt={'chars':['א'],'bboxes':[[1,2,3,4]]})
        cat,obs,images,issues,shared_rows,shared_hashes=paleo.stage({'train':[row],'validation':[{**row,'split':'validation'}]})
        self.assertEqual(len(cat),1);self.assertEqual(len(obs),2);self.assertEqual(shared_rows,{'1'});self.assertEqual(shared_hashes,{'a'*64});self.assertIsNone(obs[0]['image_sha256'])

    def test_local_hash_matching(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.png';Image.new('RGB',(10,10)).save(p);sha=digest(p);rows=[dict(source_declared_image_sha256=sha,width=10,height=10),dict(source_declared_image_sha256=sha,width=11,height=10)];paleo.verify_local_images(rows,tmp);self.assertEqual(rows[0]['image_sha256'],sha);self.assertIsNone(rows[1]['image_sha256'])

    def test_known_alias_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/egypt.STOCK_FILE;Image.new('RGB',(10,10)).save(p);sha=digest(p)
            doc={'images':[{'id':2588,'file_name':egypt.STOCK_SOURCE,'width':10,'height':10}],'categories':[{'id':1,'name':'orientation'}],'annotations':[{'id':2734,'image_id':2588,'category_id':1,'segmentation':[[1,1,4,1,4,4]],'bbox':[1,1,3,3]}]}
            paths={egypt.STOCK_FILE:p}
            for s,n in egypt.SPLITS.items():
                paths[n]=root/n;paths[n].write_text(json.dumps(doc if s=='train' else {'images':[],'categories':[],'annotations':[]}))
            hashes={egypt.STOCK_FILE:sha}
            self.assertEqual(egypt.stage(paths,hashes)[1][0]['geometry_status'],'REVIEW_REQUIRED')
            with patch.object(egypt,'STOCK_SHA256',sha):
                images,regions,issues,leaked=egypt.stage(paths,hashes,True)
            self.assertEqual(regions[0]['geometry_status'],'POLYGON_CHECKS_PASSED');self.assertTrue(regions[0]['rights_review_required']);self.assertIsNone(regions[0]['sign_id']);self.assertEqual(images[0]['source_filename'],egypt.STOCK_SOURCE)

    def test_archive_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.zip'
            with zipfile.ZipFile(p,'w') as z:z.writestr('nested/metadata.json','{}')
            r=intake.inspect_file(p);self.assertEqual(r['sha256'],digest(p));self.assertFalse(r['structure']['extracted']);self.assertEqual(r['dataset_identity'],'UNCONFIRMED')

    def test_distinct_namespaces_and_evidence(self):
        a=dict(namespace='a',sign_id='1');b=dict(namespace='b',sign_id='1');obs=dict(namespace='a',sign_id='1',observation_id='x',evidence_type='SOURCE_GRAPH_REFERENCE',identity_status='EXACT_CATALOGUE_REFERENCE',source_declared_image_sha256='a'*64,image_sha256=None)
        cat,observations,unresolved=multi.combine([('report1',[a],[obs]),('report2',[b],[])]);rows=coverage.measure(cat,observations,10)
        self.assertEqual(len(cat),2);self.assertFalse(unresolved);self.assertEqual(rows[0][4],1);self.assertEqual(rows[0][-2],0);self.assertEqual(rows[0][-1],'NO_VERIFIED_IMAGE_IN_STAGED_REPORTS')
        with self.assertRaises(ValueError):multi.combine([('r1',[a],[]),('r2',[a],[])])

    def test_review_overlay(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.png';out=Path(tmp)/'overlay.png';Image.new('RGB',(20,20),'white').save(p);before=digest(p);n=review.overlay(p,[{'annotation_id':'1','polygon':[[1,1,10,1,10,10]],'geometry_status':'POLYGON_CHECKS_PASSED'}],out);self.assertEqual(n,1);self.assertTrue(out.exists());self.assertEqual(digest(p),before)
