"""Test polygon geometry, source partitions and separation of orientation from identity."""
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from pictoglyphml.experiments.inventory_common import digest
from pictoglyphml.experiments.egyptian_segmentation_adapter import polygon_geometry, analyse, REPOSITORY


class EgyptianSegmentationTests(unittest.TestCase):
    def test_geometry(self):
        box,area=polygon_geometry([[1,1,4,1,4,5,1,5]],10,10)
        self.assertEqual(box,[1,1,4,5]);self.assertEqual(area,12)
        for polygon in ([[1,1,20,1,4,5]],[[1,1,1,1,1,1]],{'counts':[]}):
            with self.assertRaises(ValueError): polygon_geometry(polygon,10,10)

    def test_report_and_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source';source.mkdir()
            Image.new('RGB',(10,10),'white').save(source/'a.png')
            Image.new('RGB',(10,10),'black').save(source/'b.png')
            for filename,image in [('train.json','a.png'),('Validation.json','b.png')]:
                document={'images':[{'id':1,'file_name':image,'width':10,'height':10}],'categories':[{'id':1,'name':'Left Sign'}],'annotations':[{'id':1,'image_id':1,'category_id':1,'segmentation':[[1,1,4,1,4,4]],'bbox':[1,1,3,3]}]}
                (source/filename).write_text(json.dumps(document))
            def manifest():
                data={'repository':REPOSITORY,'revision':'test','trainingDataApproved':False,'databaseImportApproved':False,'files':[{'path':p.name,'sha256':digest(p)} for p in source.iterdir() if p.name!='acquisition-manifest.json']}
                (source/'acquisition-manifest.json').write_text(json.dumps(data))
            manifest();out=root/'report';result=analyse(source,out)
            self.assertEqual(result['geometry_status'],{'POLYGON_CHECKS_PASSED':2})
            regions=[json.loads(x) for x in (out/'regions.jsonl').read_text().splitlines()]
            self.assertTrue(all(r['sign_id'] is None for r in regions))
            (source/'b.png').write_bytes((source/'a.png').read_bytes());manifest()
            result=analyse(source,root/'leak')
            self.assertEqual(result['cross_split_exact_hashes'],1)
            self.assertEqual(result['geometry_status'],{'REVIEW_REQUIRED':2})
