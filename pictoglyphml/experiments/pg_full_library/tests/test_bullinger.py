import json
import tarfile
import sqlite3
import unittest
from contextlib import closing
from hashlib import md5, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pictoglyphml.experiments.pg_full_library import bullinger as b


class BullingerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / 'images' / b.SOURCE
        self.folder.mkdir(parents=True)
        (self.root / 'configuration.json').write_text(json.dumps(dict(data_root=str(self.root / 'images'))))
        self.specs = {}
        self.tsv('train.tsv', (1, 2, 3))
        self.tsv('freq_test.tsv', (4,))
        self.tsv('nonfreq_test.tsv', (5,))
        self.enterContext(patch.object(b, 'SPLITS', self.specs))
        self.enterContext(patch.object(b, 'WR_COUNTS', {'train': (2, 2), 'test': (1, 1)}))
        self.database = self.root / 'library.sqlite3'
        self.rows = [(b.WR, 'wr/train/001_1_7.jpg'), (b.WR, 'wr/train/002_4_7.jpg'), (b.WR, 'wr/test/003_3_7.jpg')]
        for letter in range(1, 6):
            self.rows.extend([(b.LINES, f'lines/{letter}/7_8.png'), (b.PAGES, f'pages/{letter}/7.jpg')])
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute('CREATE TABLE occurrences(path,member,sha)')
            db.executemany('INSERT INTO occurrences VALUES(?,?,?)',
                           [(p, m, sha256(m.encode()).hexdigest()) for p, m in self.rows])

    def tsv(self, name, letters):
        raw = 'image\ttranscription\n' + ''.join(f'lines/{i}/7_8.png\tplaceholder\n' for i in letters)
        (self.folder / name).write_bytes(raw.encode())
        self.specs[name] = (md5(raw.encode(), usedforsecurity=False).hexdigest(), len(letters), len(letters))

    def test_exact_parent_intersection_including_writer_holdout_and_aliases(self):
        gate = b.prepare(self.root)
        self.assertEqual(gate.summary['status'], 'READY')
        self.assertEqual(gate.summary['eligible_letters'], 2)
        self.assertEqual(gate.summary['eligible_writer_locators'], 1)
        for path, member in self.rows:
            digest = sha256(member.encode()).hexdigest()
            allowed = self.rows.index((path, member)) in (0, 3, 4, 5, 6)
            self.assertEqual(gate(b.SOURCE, path, member, digest) is None, allowed)
            self.assertEqual(gate('other', 'other.zip', 'other.png', digest) is None, allowed)
        self.assertIsNotNone(gate(b.SOURCE, b.LINES, 'lines/1/7_999.png', 'unknown'))
        self.assertIsNotNone(gate(b.SOURCE, b.PAGES, 'pages/1/8.png', 'unknown'))

    def test_missing_writer_split_forbids_every_bullinger_alias(self):
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("DELETE FROM occurrences WHERE member LIKE '%/test/%'")
        gate = b.prepare(self.root)
        self.assertEqual(gate.summary['status'], 'BLOCKED')
        self.assertIn('writer-retrieval', gate.summary['reason'])
        self.assertIsNotNone(gate('other', 'copy.png', '', sha256(self.rows[0][1].encode()).hexdigest()))
        self.assertIsNone(gate('other', 'good.png', '', 'otherdigest'))

    def test_changed_publisher_metadata_and_shared_parents(self):
        (self.folder / 'train.tsv').write_bytes(b'changed')
        self.assertIn('checksum', b.prepare(self.root).summary['reason'])
        self.tsv('train.tsv', (1, 2, 4))
        self.assertIn('overlap', b.prepare(self.root).summary['reason'])

    def test_no_bullinger(self):
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute('DELETE FROM occurrences')
        self.assertEqual(b.prepare(self.root).summary['status'], 'ABSENT')

    def test_verified_tar_header_fallback_does_not_extract_images(self):
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("DELETE FROM occurrences WHERE member LIKE '%/test/%'")
        path = self.folder / Path(b.WR).name
        with tarfile.open(path, 'w:gz') as tar:
            for _, member in self.rows[:3]:
                tar.addfile(tarfile.TarInfo(member))
        expected = md5(path.read_bytes(), usedforsecurity=False).hexdigest()
        with patch.object(tarfile.TarFile, 'extractfile', side_effect=AssertionError('image extracted')):
            with patch.object(b, 'WR_MD5', expected):
                gate = b.prepare(self.root)
                self.assertEqual(gate.summary['writer_membership'], 'verified_tar_headers')
                self.assertIsNotNone(gate(b.SOURCE, b.PAGES, 'pages/3/7.jpg', 'extra'))
            self.assertIn('checksum', b.prepare(self.root).summary['reason'])
