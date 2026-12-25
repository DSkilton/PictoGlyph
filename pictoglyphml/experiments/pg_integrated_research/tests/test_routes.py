from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pictoglyphml.experiments.pg_integrated_research import routes


def row(group, start=101, end=200, text='aaa'):
    return dict(group=group, date_min=start, date_max=end, date_basis='origDate', region='Siracusa',
                ids=['ISic001'], tokens=list(text))


class Archive:
    def read(self, name):
        return b'<TEI><origin><origPlace><placeName type="ancient" ref="http://pleiades.stoa.org/places/462503"/><geo>37.08,15.27</geo></origPlace></origin></TEI>'


class RouteTests(unittest.TestCase):
    def test_dates_and_city_alignment(self):
        sites = {50455: (37.08, 15.27)}
        self.assertEqual(routes._site(row('a'), sites, Archive()), 50455)
        self.assertIsNone(routes._site(row('a', 99), sites, Archive()))
        self.assertIsNone(routes._site(row('a', 200, 301), sites, Archive()))
        self.assertIsNone(routes._site(row('a'), {50455: (39., 15.)}, Archive()))
        self.assertIsNone(routes._site(row('a') | dict(region='Messina'), sites, Archive()))

    def test_match_excludes_distant_and_non_overlapping_controls(self):
        sites = {1: (0, 0), 2: (0, 1), 3: (0, 1.1), 4: (0, 2)}
        mapping = dict(q=1, a=2, b=3, c=4)
        edges = {frozenset((1, 2))}
        train = [row('a'), row('c')]
        self.assertFalse(routes._contrast(row('q'), train, mapping, sites, edges))
        self.assertFalse(routes._contrast(row('q'), train + [row('b', 201, 300)], mapping, sites, edges))
        pairs = routes._contrast(row('q'), train + [row('b', text='bbb')], mapping, sites, edges)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]['control_mean'], 0.)
        self.assertEqual(pairs[0]['linked_mean'], 1.)

    def test_cache_verification(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                routes.prefetch(Path(tmp), True)
            with self.assertRaises(ValueError):
                routes._verify('LICENSE', b'tampered')
