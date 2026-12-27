import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pictoglyphml.experiments.pg_symbol_research.visual_review import PARTS, write


class VisualReviewTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.stage = Path(folder.name)
        self.page = self.stage/'evidence.html'

    def test_missing_stub_archives(self):
        for phase in ('P46', 'P47', 'P50'):
            write(phase, self.stage)
        self.assertFalse(self.page.exists())

    def test_offline_normalised_clusters_and_escaped_identifiers(self):
        for panel in ('hiragana', 'sicily-greek'):
            np.savez_compressed(self.stage/f'{panel}-clusters.npz', centres=np.zeros((1, 256)), train_cluster=[0])
            rows = [dict(cluster=0, n=1, groups=1, labels={'<script>': 1}, examples=['A&B'])]
            (self.stage/f'{panel}-clusters-families.json').write_text(json.dumps(rows))
        write('P46', self.stage)
        page = self.page.read_text()
        self.assertEqual(page.count('data:image/png;base64,'), 2)
        self.assertIn('A&amp;B', page)
        self.assertNotIn('<script>', page)

    def test_recovery_credit_and_vote_integrity(self):
        path = self.stage/'sicily-greek-recovery.npz'
        votes = {key: np.zeros((3, 3)) for _, key in PARTS}
        votes.update(ids=['<script>', '2', '3'], truth=[0, 1, -1], classes=['α','β','γ'], adjacent=[['<', '>']]*3,
                     combined=[[0, 1, 2]]*3, image_neighbours=[[1, 0, 2]]*3,
                     combined_credit=[1., 0., 0.], image_neighbours_credit=[0., 1., 0.])
        np.savez_compressed(path, total=np.zeros((3, 3)), **votes)
        write('P50', self.stage)
        page = self.page.read_text()
        for name in ('Improved', 'Worse', 'Tied'):
            self.assertIn(f'<b>{name}</b> 1', page)
        self.assertEqual(page.count('<th>Material</th>'), 3)
        self.assertIn('outside training vocabulary', page)
        self.assertNotIn('<script>', page)
        np.savez_compressed(path, total=np.ones((3, 3)), **votes)
        with self.assertRaisesRegex(ValueError, 'votes'):
            write('P50', self.stage)
