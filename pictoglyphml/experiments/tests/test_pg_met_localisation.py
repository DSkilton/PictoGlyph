import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pictoglyphml.experiments import pg_met_localisation as l, pg_met_screening as s, pg_research_common as c, pg_met_review as met


class Encoder:
    def __init__(self):
        self.profile={k:'synthetic' for k in ('model','revision','device','hardware','dtype','torch','transformers','numpy','pillow','text_padding','text_max_length','image_encoder_sha256')}
        self.profile['prompts']=s.PROMPTS

    def __call__(self,images):
        return np.array([[im.getpixel((0,0))[0]/255]*4+[.4]*4 for im in images])


class LocalisationTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);self.base=Path(temp.name);self.root=self.base/'data';self.batch=self.base/'screen';self.batch.mkdir();self.encoder=Encoder();self.queue=[];self.index=[]
        for oid,red in enumerate((220,30,180,60,200,40,190,70),1):
            path=self.root/'met-pilot/images/commons-met'/str(oid)/f'{100+oid}.png';path.parent.mkdir(parents=True);im=Image.new('RGB',(80,60),(red,oid,0));im.save(path);sha=c.sha(path);path.with_suffix('.json').write_text(json.dumps({'pageid':100+oid,'sha256':sha,'license':'CC0'}));evidence,_=met.commons_links(path,self.root)
            row={'candidate_id':str(oid),'object_id':str(oid),'image_sha256':sha,'local_image_path':str(path.relative_to(self.root)),'evidence':evidence,'department':'Egyptian Art' if oid==1 else 'Greek and Roman Art','catalogue_hint':oid%3==0,'catalogue_public_domain':True,'title':'Synthetic','catalogue_metadata':{},'object_url':f'https://www.metmuseum.org/art/collection/search/{oid}','training_approved':False}
            self.index.append(row)
            if oid<=4:
                scores=self.encoder([im])[0];self.queue.append({**row,'prompt_scores':scores.tolist(),'screening_margin':float(l.margins([scores],1)[0]),'preview':'unused.jpg'})
        c.write_json(self.batch/'queue.json',self.queue);(self.batch/'evidence_index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.index));c.write_json(self.batch/'summary.json',{'queue_sha256':c.sha(self.batch/'queue.json'),'sample_scored':4,'dataset_root':str(self.root),'profile':{**self.encoder.profile,'batch_size':8},'index_sha256':c.sha(self.batch/'evidence_index.jsonl')})
        self.review=self.batch/'screening_review.csv';self.reviews=[{**r,'decision':'WRITING_VISIBLE' if int(r['object_id'])%2 else 'NO_WRITING_VISIBLE','reviewer':'Tester','notes':''} for r in self.queue];s.write_csv(self.review,s.REVIEW_FIELDS,self.reviews)

    def run_pilot(self):
        return l.localise(self.batch,self.review,self.base/'loc',self.encoder,negatives=2)

    def test_threshold_and_hint(self):
        report,_=l.threshold_report(self.queue,l.load_reviews(self.queue,self.review));self.assertEqual(report['siglip']['recall'],1);self.assertEqual(report['siglip']['fp'],0);self.assertEqual(report['auc'],1);self.assertAlmostEqual(report['threshold'],180/255-.4)

    def test_window_geometry_nms_and_heatmap(self):
        boxes=l.windows((4,5,74,65),(.75,.5,.33));self.assertEqual(len(boxes),len(set(boxes)));self.assertTrue(all(4<=a<c<=74 and 5<=b<d<=65 for a,b,c,d in boxes));self.assertEqual(l.iou((0,0,10,10),(5,5,15,15)),25/175);self.assertEqual(l.propose([(0,0,10,10),(1,1,10,10),(20,20,30,30)],[.5,.4,-.1],4),[0]);self.assertEqual(l.windows((0,0,5,5),(.5,.25)),[(0,0,5,5)])

    def test_pilot_and_region_crop_evaluation(self):
        result=self.run_pilot();loc=self.base/'loc';self.assertEqual(result['processed'],4);self.assertGreater(result['crop_proposals'],0);self.assertFalse(result['training_approved']);regions=l.read_json(loc/'region_queue.json');crops=l.read_json(loc/'crop_queue.json');self.assertIn('data:image/jpeg;base64,',(loc/'regions-review.html').read_text());self.assertNotIn('screening_review', (loc/'regions-review.html').read_text());self.assertTrue(all(r['partition']=='unassigned' for r in crops))
        region_review=loc/'region_review.csv';s.write_csv(region_review,l.REGION_FIELDS,[{**r,'reviewer':'Tester','decision':'REGIONS_MARKED' if r['regions'] else 'NO_WRITING_VISIBLE','boxes_json':json.dumps([p['bbox'] for p in r['regions']]),'notes':''} for r in regions]);report=l.evaluate_regions(loc,region_review,self.base/'reg_eval');self.assertEqual(report['recall_iou_50'],1)
        crop_review=loc/'crop_review.csv';s.write_csv(crop_review,l.CROP_FIELDS,[{**crops[0],'reviewer':'Tester','decision':'SINGLE_SIGN','script':'unknown','label':'','notes':''}]);report=l.evaluate_crops(loc,crop_review,self.base/'crop_eval');self.assertEqual(report['single_sign_fraction_definite'],1)
        (loc/crops[0]['crop_path']).write_bytes(b'changed')
        with self.assertRaises(ValueError):l.evaluate_crops(loc,crop_review,self.base/'invalid')

    def test_independent_threshold(self):
        self.run_pilot();loc=self.base/'loc';out=self.base/'validation';result=l.independent_screen(self.batch,loc,out,self.encoder,limit=4);self.assertEqual(result['sample_scored'],4);rows=l.read_json(out/'queue.json');self.assertFalse({r['object_id'] for r in rows}&{r['object_id'] for r in self.queue});review=out/'screening_review.csv';s.write_csv(review,s.REVIEW_FIELDS,[{**r,'reviewer':'Tester','decision':'WRITING_VISIBLE' if int(r['object_id'])%2 else 'NO_WRITING_VISIBLE','notes':''} for r in rows]);report=l.validate_threshold(out,review,loc,self.base/'validation_eval');self.assertEqual(report['siglip']['recall'],1);self.assertEqual(report['threshold'],l.read_json(loc/'screening_threshold.json')['threshold'])

    def test_reviewed_retrieval_only_egyptian_single_sign(self):
        self.run_pilot();loc=self.base/'loc';crops=l.read_json(loc/'crop_queue.json');review=loc/'crop_review.csv'
        s.write_csv(review,l.CROP_FIELDS,[{**crops[0],'reviewer':'Tester','decision':'SINGLE_SIGN','script':'Egyptian hieroglyphs','label':'','notes':''},{**crops[1],'reviewer':'Tester','decision':'MULTIPLE_SIGNS','script':'Egyptian hieroglyphs','label':'','notes':''},{**crops[2],'reviewer':'Tester','decision':'SINGLE_SIGN','script':'Cuneiform','label':'','notes':''}])
        class FakeRetrieval:
            profile={'synthetic':True}
            def __call__(self,images):return [[{'symbol':'Egyptian hieroglyphs::G17','cosine':.5}] for _ in images]
        result=l.retrieve_reviewed_crops(loc,review,self.base/'retrieval',FakeRetrieval());self.assertEqual(result['retrieved'],1);self.assertFalse(result['training_approved'])

    def test_review_and_profile_guards(self):
        s.write_csv(self.review,s.REVIEW_FIELDS,self.reviews[:-1]);self.assertRaises(ValueError,self.run_pilot);s.write_csv(self.review,s.REVIEW_FIELDS,self.reviews);self.encoder.profile['revision']='changed';self.assertRaises(ValueError,self.run_pilot)

    def test_changed_image_is_excluded(self):
        path=self.root/self.queue[0]['local_image_path'];Image.new('RGB',(80,60),'blue').save(path);result=self.run_pilot();self.assertEqual(result['issues'],1);self.assertEqual(result['processed'],3)


if __name__=='__main__':unittest.main()
