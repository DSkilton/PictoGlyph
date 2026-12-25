import unittest

from pictoglyphml.experiments.pg_integrated_research import bridge, reasoning, semantics


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.train = [dict(group='a',tokens=list('ACA'),sequences=[list('ACA')]),
                      dict(group='b',tokens=list('BCB'),sequences=[list('BCB')])]

    def test_variants_use_visible_neighbours_and_preserve_boundaries(self):
        model = reasoning.Evidence(self.train,17)
        def query(mid):
            return bridge.variants(model, dict(sequences=[list('XX'),list('A'+mid+'A'),list('AB')],
                                               sequence_ids=['other','q','q']), 'q')
        a, b = query('Z'), query('B')
        self.assertEqual(a['damaged'],'A?AAB')
        self.assertEqual(a['clean'],'AZAAB')
        self.assertEqual(a['integrated'],b['integrated'])
        self.assertEqual(a['sequence'],'ACAAB')

    def test_bridge_uses_same_anchors_and_cue_queries(self):
        fit = [('a','a','ACA','son'),('b','b','BCB','city')]
        queries = [('c','c','ACA','son'),('d','d','BCB','city')]
        val = [dict(group=g,sequence_ids=[i],sequences=[list(text)]) for g,i,text,_ in queries]
        result = bridge.run(self.train,val,fit,queries,17,semantics._blind_task)
        self.assertEqual(result['n'],2)
        self.assertEqual(result['hidden_letters'],2)
        self.assertEqual(result['methods']['clean'],semantics._blind_task(fit,queries,17)['value'])
        val[0]['sequence_ids'] = ['wrong']
        with self.assertRaisesRegex(ValueError,'misaligned'):
            bridge.run(self.train,val,fit,queries,17,semantics._blind_task)
