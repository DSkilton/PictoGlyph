import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from pictoglyphml.experiments.pg_sign_investigation import provenance as p


def document(group, tokens, site, period):
    return dict(group=group, tokens=list(tokens), sequences=[list(tokens)], meta=dict(site=site, period=period))


class CatalogueTests(unittest.TestCase):
    def test_damaged_dates_material_and_disputed_sites(self):
        self.assertIsNone(p._aegean([dict(site='A', period='LH iii?'), dict(site='B')], False)['site'])
        self.assertIsNone(p._aegean([dict(period='LM IA–B')], True)['period'])
        self.assertEqual(p._aegean([dict(period='LM IA')], True)['period'], 'lm ia')
        ancient = dict(region='Sicily', date_min=-200, date_max=-1, material='Limestone from site A')
        self.assertEqual(p._classical(ancient), dict(period='200–1 BCE', site=None, material='limestone'))
        self.assertIsNone(p._classical(dict(ancient, date_max=1))['period'])
        self.assertIsNone(p._classical(dict(ancient, date_max=0))['period'])

    def test_indus_uses_only_agreed_motif_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            with ZipFile(Path(tmp)/'cisi.zip','w') as z:
                for i,values in enumerate([['unicorn II seal'], ['unicorn I seal', 'unicorn V seal'], ['unicorn II seal from X']]):
                    z.writestr(f'root/corpus/one/m{i}.json', json.dumps([dict(description=v) for v in values]))
            self.assertEqual(dict(p._motifs(Path(tmp))), {'indus:m0':'unicorn ii seal'})

    def test_held_targets_cannot_select_winners(self):
        train = [document('a','abc','A','early'), document('b','def','B','late')]
        val = [document('c','abc','A','early'), document('d','def','C','unseen'), document('e','abc',None,None)]
        rows, audit = p._panel('demo',train,val,'period','cpu')
        self.assertEqual(rows[0]['n'],2)
        self.assertEqual(rows[0]['value'],.5)
        val[0]['meta']['period']='late'
        _, other = p._panel('demo',train,val,'period','cpu')
        self.assertEqual([r['winners'] for r in audit['predictions']], [r['winners'] for r in other['predictions']])

    def test_site_removed_before_refitting_and_missing_fold_blocked(self):
        train = [document('a','abc','A','early'), document('b','abc','B','late'),
                 document('c','def','C','early'), document('d','ijk','D','late')]
        val = [document('e','abc','A','early'), document('f','def','B','late')]
        rows, audit = p._panel('demo',train,val,'period','cpu',True)
        self.assertEqual([q['fit_n'] for q in audit['predictions']], [3,3])
        self.assertEqual(audit['predictions'][0]['winners']['profile'],['late'])
        self.assertTrue(all(r['value'] is not None for r in rows))
        rows, audit = p._panel('demo',train[:2],val,'period','cpu',True)
        self.assertTrue(all(r['status']=='BLOCKED_DATA' for r in rows))
        self.assertEqual(audit['unsupported_folds_n'],2)

    def test_no_cross_break_feature(self):
        row = dict(tokens=['AB','CD','E'],sequences=[['AB'],['CD','E']])
        self.assertNotIn(('AB','CD'),p._features(row))
        self.assertIn(('CD','E'),p._features(row))
