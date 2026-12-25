import unittest

from pictoglyphml.experiments.pg_integrated_research import networks


def row(group, place, year, signs='aaa', split='train'):
    return dict(group=group, split=split, tokens=list(signs), region=place, region_basis='catalogue',
                date_basis='edition', date_min=year, date_max=year)


class NetworkTests(unittest.TestCase):
    def setUp(self):
        self.val = [row(k, 'A', 500, split='validation') for k in ('q1', 'q2')]
        self.train = [row('a', 'A', 350), row('b', 'B', 349, 'bbb')]

    def test_same_region_and_strict_past(self):
        ineligible = [row('c', 'B', 349, 'bbb') | dict(date_max=350),
                      row('d', 'B', 500, 'bbb'), row('e', 'B', 501, 'bbb')]
        result = networks.run(self.train + ineligible, self.val, 17, None)
        self.assertEqual(result['P12']['value'], 1.)
        self.assertEqual(result['P13']['value'], 1.)
        self.assertEqual(result['P14']['status'], 'BLOCKED_DATA')

    def test_unsupported_contributes_tie_without_resampling(self):
        val = self.val + [row('q3', 'C', 100, split='validation')]
        small = networks.run(self.train, val, 17, None)
        large = networks.run(self.train + [row('c', 'C', 75)], val, 17, None)
        self.assertEqual(small['P12']['validation_keys_sha256'], large['P12']['validation_keys_sha256'])
        self.assertEqual(small['P13']['validation_keys_sha256'], large['P13']['validation_keys_sha256'])
        self.assertEqual(small['P12']['value'], 2/3)
        self.assertEqual(small['P13']['supported'], 2)
        self.assertEqual(large['P12']['supported'], 3)
        self.assertEqual(large['P13']['supported'], 2)

    def test_reserved_and_shared_groups_rejected(self):
        for bad in (dict(split='test'), dict(group='q1')):
            with self.assertRaises(ValueError):
                networks.run([self.train[0] | bad], self.val, 17, None)

    def test_personal_name_exclusion(self):
        data = """<TEI><origin><origPlace><geo>38.3, 15.6</geo></origPlace></origin>
        <div type="edition" subtype="primary">αβγ<persName><name>ΕΛΕΝΗ</name></persName>
        <supplied><persName><name>ΑΒΓ</name></persName></supplied>
        <persName><name>ΑΒΓ<unclear>δ</unclear></name></persName>δ</div></TEI>"""
        point, names, residual = networks._evidence(data)
        self.assertEqual(point, (38.3, 15.6))
        self.assertEqual(names, {'ελενη'})
        self.assertEqual(residual, 'αβγδ')

    def test_geographic_and_name_edges_are_independent_of_validation_names(self):
        train = self.train + [row('c', 'C', 300)]
        profiles = {r['group']: networks._profile(r['tokens']) for r in train + self.val}
        metadata = {k: ((38, x), {name}, profiles[k]) for k, x, name in
                    [('a', 0, 'one'), ('b', 1, 'two'), ('c', 5, 'one'), ('q1', 0, 'two'), ('q2', 0, 'two')]}
        geo, contact = networks._neighbours(train, self.val, profiles, metadata)
        self.assertAlmostEqual(geo['value'], -.5)
        self.assertAlmostEqual(contact['value'], 1.)
        self.assertEqual(contact['edges'], [dict(a='A', b='C', forms=1, example_groups=['a', 'c'])])
        self.assertEqual(contact['trade_or_migration'], 'BLOCKED_DATA')
