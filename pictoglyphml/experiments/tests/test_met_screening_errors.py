import csv
import unittest
from PIL import Image
from pictoglyphml.experiments import met_localisation as localisation, met_screening as screening, met_screening_errors as errors
from pictoglyphml.experiments.tests import test_met_localisation as fixtures


class ErrorInspectionTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.LocalisationTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.run_pilot()
        self.base = fixture.base
        self.root = fixture.root
        self.localised = self.base / 'loc'
        self.batch = self.base / 'validation'
        localisation.independent_screen(fixture.batch, self.localised, self.batch, fixture.encoder, limit=4)
        self.rows = localisation.read_json(self.batch / 'queue.json')
        self.review = self.batch / 'screening_review.csv'
        decisions = {'5':'NO_WRITING_VISIBLE','6':'WRITING_VISIBLE','7':'UNCERTAIN','8':'NO_WRITING_VISIBLE'}
        screening.write_csv(self.review, screening.REVIEW_FIELDS, [{**r,'reviewer':'Tester','notes':'<script>unsafe</script>','decision':decisions[r['object_id']]} for r in self.rows])

    def test_error_membership_and_images(self):
        before = self.review.read_bytes()
        out = self.base / 'errors'
        report = errors.inspect_errors(self.batch, self.review, self.localised, out)
        self.assertEqual((report['false_negatives'],report['false_positives'],report['verified_images']), (1,1,2))
        with (out/'errors.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({(r['object_id'],r['error_type']) for r in rows},{('5','FP'),('6','FN')})
        for row in rows:
            with Image.open(out/row['image']) as im:
                self.assertEqual(im.size,(80,60))
        self.assertEqual(self.review.read_bytes(),before)
        page = (out/'index.html').read_text()
        self.assertIn('&lt;script&gt;unsafe&lt;/script&gt;',page)
        self.assertNotIn('<script>unsafe</script>',page)
        with self.assertRaises(ValueError):
            errors.inspect_errors(self.batch,self.review,self.localised,out)

    def test_changed_source_is_not_displayed(self):
        row = next(r for r in self.rows if r['object_id']=='5')
        Image.new('RGB',(80,60),'red').save(self.root/row['local_image_path'])
        report = errors.inspect_errors(self.batch,self.review,self.localised,self.base/'changed')
        self.assertEqual(report['verified_images'],1)
        self.assertEqual(report['false_positives'],1)
        self.assertIn('Image unavailable',(self.base/'changed/index.html').read_text())


if __name__=='__main__':
    unittest.main()
