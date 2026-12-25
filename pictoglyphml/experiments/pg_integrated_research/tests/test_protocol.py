import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.experiments.pg_integrated_research import design, reasoning, report
from pictoglyphml.experiments.pg_integrated_research.__main__ import main


def row(i, text, split='train'):
    return dict(group=f'g{i}', tokens=list(text), sequences=[list(text)], ordered=True, split=split,
                date_min=i*20, date_max=i*20+5, date_basis='test fixture', region='AB'[i % 2], region_basis='fixture')


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.train = [row(i, 'ABIAC' if i % 2 else 'ACIBA') for i in range(8)]
        self.val = [row(9, 'ABIPA', 'validation'), row(10, 'ACC', 'validation')]

    def test_disjoint_nested_stable(self):
        rows = self.train + self.val
        arms, val = design.arms(rows, 17, .25)
        self.assertEqual((arms,val), design.arms(rows[::-1], 17, .25))
        self.assertEqual((len(arms['selected']), len(arms['full'])), (2, 8))
        self.assertTrue(all(r in arms['full'] for r in arms['selected']))
        self.assertEqual(set(r['group'] for r in val), {'g9','g10'})
        for bad in [dict(rows[0], split='test', group='unknown'), dict(rows[0], split='validation')]:
            with self.assertRaises(ValueError):
                design.arms(rows + [bad], 17, .25)

    def test_hidden_targets_have_no_vote(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            def ranked(letter):
                result = reasoning.run(self.train, [row(9, 'A'+letter+'I', 'validation')], 17, output)
                return result, json.loads((output/'readings.jsonl').read_text())['ranked']
            a, ra = ranked('B')
            b, rb = ranked('Z')
            self.assertEqual(ra, rb)
            self.assertEqual((b['n'],b['supported'],b['value']), (1,0,0.))
            self.assertEqual(a['validation_keys_sha256'],b['validation_keys_sha256'])
            self.assertNotIn('g9', [g for v in rb for g in v['witnesses']])
            with self.assertRaises(ValueError):
                reasoning.run(self.train, self.train, 17, output)

    def test_graph_diagonal_needs_distinct_occurrences(self):
        evidence = reasoning.Evidence([row(1,'AAC')], 17)
        self.assertEqual(evidence.counts['edge','A'].tolist(), [1.,1.])
        self.assertEqual(evidence.counts['edge','C'].tolist(), [1.,0.])

    def test_cannot_compare_different_queries(self):
        group = dict(groups=1)
        a = dict(status='COMPLETE', metric='top1', n=1, value=.7, baseline=.2, note='', validation_keys_sha256='a')
        spec = dict(train=group,validation=group,P18=a)
        with self.assertRaisesRegex(ValueError,'Unmatched'):
            list(report.summarise({'x':dict(full=spec, selected=dict(spec,P18=dict(a,validation_keys_sha256='b')))}))

    def test_cli_writes_compares_and_verifies_resume(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp)/'result'
            args = ['--output',str(out),'--sources','lire','--research-root',tmp]
            inputs = ({'lire':self.train+self.val}, dict(credit='Fixture',source='https://example.org'))
            with patch('pictoglyphml.experiments.pg_integrated_research.__main__._source', return_value=inputs):
                self.assertEqual(main(args),0)
                with (out/'summary.csv').open() as stream:
                    comparison = list(csv.DictReader(stream))
                masked = next(r for r in comparison if r['phase']=='P18')
                self.assertEqual((masked['n'],masked['selected_groups'],masked['full_groups']),('4','2','8'))
                self.assertIn('Hidden letter recovery',(out/'index.html').read_text())
                with self.assertRaises(FileExistsError):
                    main(args)
                with patch.object(reasoning,'run',side_effect=AssertionError('repeated')):
                    self.assertEqual(main(args+['--resume']),0)
                with self.assertRaisesRegex(ValueError,'Changed data'):
                    main(args+['--resume','--fraction','.5'])
                (out/'PAUSE').touch()
                self.assertEqual(main(args+['--resume']),0)
                self.assertEqual(json.loads((out/'summary.json').read_text())['status'],'PAUSED')
                (out/'PAUSE').unlink()
                (out/'lire-full/readings.jsonl').write_text('changed')
                with patch('traceback.print_exc'):
                    self.assertEqual(main(args+['--resume']),1)
                self.assertIn('changed',json.loads((out/'summary.json').read_text())['errors']['lire'])
