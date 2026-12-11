import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw
from pictoglyphml.experiments import pg_segmentation_benchmark as s
from pictoglyphml.experiments import pg_research_common as c


class SegmentationBenchmarkTests(unittest.TestCase):
    def test_one_to_one_and_ignore(self):
        result=s.counts([(0,0,10,10),(0,0,9,9),(20,20,30,30)],[(0,0,10,10)],[(20,20,30,30)],.5)
        self.assertEqual((result['tp'],result['fp'],result['fn'],result['ignored_predictions']),(1,1,0,1))
        self.assertEqual(s.counts([],[(0,0,10,10)],[],.5)['fn'],1)
        self.assertEqual(s.counts([(0,0,10,10)],[],[],.5)['fp'],1)

    def test_proposals_on_simple_glyphs(self):
        image=Image.new('RGB',(100,100),'white');draw=ImageDraw.Draw(image)
        draw.rectangle((10,10,19,29),fill='black');draw.rectangle((45,10,54,29),fill='black')
        for method in s.METHODS:
            boxes,truncated=s.proposals(image,method)
            self.assertGreaterEqual(len(boxes),2);self.assertEqual(truncated,0)
            self.assertTrue(all(0<=a<b<=100 and 0<=c<d<=100 for a,c,b,d in boxes))

    def test_transitive_groups(self):
        pages=[{'sha256':str(i),'groups':g} for i,g in enumerate([['a'],['b'],['a','b'],['c']])]
        left,right=s.split_pages(pages)
        self.assertFalse({g for p in left for g in p['groups']} & {g for p in right for g in p['groups']})

    def test_end_to_end_and_invalid_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rows=[]
            for i in range(6):
                path=root/f'{i}.png';im=Image.new('RGB',(100,100),'white');draw=ImageDraw.Draw(im);draw.rectangle((10+i,10,19+i,29),fill='black');draw.rectangle((45,10,54,29),fill='black');im.save(path)
                row={'level':'sign','image_path':str(path),'image_sha256':c.sha(path),'width':100,'height':100,'orientation':1,'status':'SOURCE_PROVIDED_UNVERIFIED','split_group':f'p{i}','x1':10+i,'y1':10,'x2':20+i,'y2':30,'partition':'test' if i==5 else ''}
                rows.extend([row,dict(row,x1=45,x2=55)])
            rows[8]['x1']=-1
            manifest=root/'manifest.csv'
            with manifest.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
            result=s.run(manifest,root,root/'result')
            self.assertEqual(result['pages'],4);self.assertEqual(result['excluded_pages'],2);self.assertEqual(set(result['evaluation']),{result['winner']});self.assertEqual(set(result['development']),set(s.METHODS));self.assertTrue((root/'result'/'index.html').is_file())


if __name__=='__main__':unittest.main()
