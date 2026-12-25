import csv
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

from pictoglyphml.experiments.pg_evidence_fusion import letters, report, submit
from pictoglyphml.experiments.pg_evidence_fusion.__main__ import _check, _prior, main
from pictoglyphml.experiments.pg_integrated_research import reasoning


def row(i, s, split='train'):
    return dict(group='g'+str(i), split=split, tokens=list(s), sequences=[list(s)], ordered=True,
                date_min=20*i, date_max=20*i+1, date_basis='fixture',region='AB'[i%2],region_basis='fixture',material='stone')


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.train = [row(i,'ABIAC' if i%2 else 'ACIBA') for i in range(20)]
        self.val = [row(30,'ABI','validation'),row(31,'ACXAB','validation')]

    def test_switch_marginals_and_decisions_reconcile(self):
        with TemporaryDirectory() as tmp:
            result = letters.run(self.train,self.val,17,Path(tmp))
            a,b,c = [result[k] for k in ('P19','P20','P26')]
            for key, mask in [('fields',7),('with_graph',15)]:
                self.assertAlmostEqual(sum(r['mean_pp'] for r in a[key].values()),100*(a['all_switches'][mask]['top1']-a['baseline']))
            self.assertEqual(b['folds'],5)
            self.assertAlmostEqual(sum(b['mean_weights']),1)
            self.assertGreaterEqual(b['oracle_top1'],a['value'])
            self.assertEqual(c['suggested']['n']+c['review']['n'],a['n'])
            self.assertEqual(c['conflict']['n']+c['agreement']['n'],a['n'])
            self.assertGreaterEqual(c['value'], b['value'])

    def test_hidden_target_does_not_vote_or_change_weights(self):
        with TemporaryDirectory() as tmp:
            dst=Path(tmp)
            def test(letter):
                r=letters.run(self.train,[row(30,'A'+letter+'I','validation')],17,dst)
                return r,json.loads((dst/'readings.jsonl').read_text(encoding='utf8'))
            a,x=test('B')
            b,y=test('Z')
            for key in ('experts','switches','ranked','suggest','conflict'):
                self.assertEqual(x[key],y[key])
            for candidate in y['ranked']:
                self.assertAlmostEqual(candidate['mixture_score'],sum(candidate['contributions']),places=6)
            self.assertFalse(y['supported'])
            self.assertEqual((b['P20']['n'], b['P20']['value']), (1,0))
            self.assertEqual(a['P20']['coefficients'], b['P20']['coefficients'])
            self.assertTrue(all(g!='g30' for c in x['ranked'] for g in c['training_examples']))

    def test_training_only_and_replay(self):
        with self.assertRaises(ValueError):
            letters.fit_gate(self.train+self.val,17)
        with TemporaryDirectory() as tmp:
            for item in [dict(self.val[0],split='test'),dict(self.val[0],group='g0')]:
                with self.assertRaises(ValueError):
                    letters.run(self.train,[item],17,Path(tmp))
            reference = dict(train=1,validation=2,P18=reasoning.run(self.train,self.val,17,Path(tmp)))
            result = dict(train=1,validation=2,**letters.run(self.train,self.val,17,Path(tmp)))
            _check(reference,result)
            reference['P18']['validation_keys_sha256'] = 'other'
            with self.assertRaises(ValueError):
                _check(reference,result)

    def test_matched_support_and_incompatible_queries(self):
        runs = {}
        for i,arm in enumerate(report.BUDGETS):
            gains = dict(a=.01*i,b=.03*i, **{arm:.7})
            r = dict(status='COMPLETE',n=6,metric='cosine_gain',baseline=0,value=sum(gains.values())/6,
                     validation_keys_sha256='same',gains=gains)
            runs[arm]=dict(validation='same',P24=r)
        row,=report.compare('sample',runs)
        self.assertEqual(row['common_groups'],2)
        self.assertAlmostEqual(row['common_selected'],.02)
        self.assertAlmostEqual(row['common_full'],.06)
        runs['full']['P24']['validation_keys_sha256']='different'
        with self.assertRaises(ValueError):
            list(report.compare('sample',runs))

    def test_resume_and_tamper(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), patch(
                'pictoglyphml.experiments.pg_contextual_research.__main__._source',
                return_value=({'lire':self.train+self.val},{})):
            out=Path(tmp)/'out'
            args=['text','--sources','lire','--output',str(out),'--offline']
            main(args)
            main(args+['--resume'])
            with (out/'runs.csv').open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual({r['arm'] for r in rows},set(report.BUDGETS))
            self.assertFalse(json.loads((out/'summary.json').read_text())['reserved_test_evaluated'])
            self.assertIn('BLOCKED_DATA',{r['status'] for r in rows if r['phase']=='P25'})
            with self.assertRaises(FileExistsError):
                main(args)
            (out/'lire-full/readings.jsonl').write_text('modified')
            with self.assertRaisesRegex(ValueError,'changed'):
                main(args+['--resume'])

    def test_queue_command_foreground_guard_and_reserved_scope(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            base=Path(tmp)
            lock=base/'lock'
            lock.touch()
            prior=base/'previous'
            prior.mkdir()
            info=dict(fraction=.25, samples=[17,42,73], seed=17, status='FINISHED',reserved_test_evaluated=False,
                      image_evaluation_requested=True, studies={f'image-{i}':{} for i in range(15)})
            for name in ('run','summary'):
                (prior/f'{name}.json').write_text(json.dumps(info))
            queue=Mock(logs=base)
            queue.get.return_value={'state':'QUEUED'}
            queue.settings.return_value=dict(locks=[str(lock)],paused=True)
            args=queue,dict(state='ONLINE'),prior,base/'next',lock
            with self.assertRaises(RuntimeError):
                submit.enqueue(queue,{},*args[2:])
            submit.enqueue(*args)
            opts=queue.submit.call_args
            self.assertEqual(opts.kwargs['target'],'0')
            self.assertFalse(opts.kwargs.get('child_locks',False))
            self.assertEqual(opts.args[1][-2:],['--device','cuda'])
            self.assertIn('images',opts.args[1])
            queue.pause.assert_not_called()
            (prior/'run.json').write_text(json.dumps(dict(info,reserved_test_evaluated=True)))
            with self.assertRaises(ValueError):
                _prior(prior)
