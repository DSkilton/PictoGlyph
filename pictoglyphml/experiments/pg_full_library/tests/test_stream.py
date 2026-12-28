import io
import json
import sqlite3
import tarfile
import unittest
import warnings
import zipfile
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from pictoglyphml.experiments.pg_full_library import stream
from pictoglyphml.experiments.pg_image_library.additional import _grey, _tile


def png(i, alpha=False):
    image = Image.new('RGBA', (20, 28), (0, 0, 0, 0) if alpha else 'white')
    for y in range(6, 20):
        image.putpixel((i % 10 + y % 3 + 2, y), (0, 0, i, 255))
    raw = io.BytesIO()
    image.save(raw, 'PNG')
    return raw.getvalue()


class ReaderTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.library = Path(tmp.name).resolve()
        self.data = self.library / 'data'
        self.data.mkdir()
        (self.library / 'configuration.json').write_text(json.dumps({'data_root': str(self.data)}))
        self.path = self.library / 'library.sqlite3'
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE cursor(k,v);
                INSERT INTO cursor VALUES ('complete',1),('candidates',1);
                CREATE TABLE occurrences(n INTEGER PRIMARY KEY, sha, collection, path, member, bytes, blocked);
                CREATE INDEX occurrence_path ON occurrences(path,member);
                CREATE TABLE candidates(sha TEXT PRIMARY KEY,n INTEGER);
                CREATE INDEX candidate_n ON candidates(n);
                CREATE TABLE protected(sha TEXT PRIMARY KEY);
                CREATE TABLE qa(sha TEXT PRIMARY KEY,n,status);
            """)

    def candidate(self, path, member, raw, prior='PASS', blocked=False, protected=False):
        with closing(sqlite3.connect(self.path)) as db, db:
            digest = sha256(raw).hexdigest()
            n = db.execute('INSERT INTO occurrences VALUES(NULL,?,?,?,?,?,?)',
                           (digest, 'group', path, member, len(raw), int(blocked))).lastrowid
            db.execute('INSERT INTO candidates VALUES(?,?)', (digest, n))
            if protected:
                db.execute('INSERT INTO protected VALUES(?)', (digest,))
            if prior:
                db.execute('INSERT INTO qa VALUES(?,?,?)', (digest, n, prior))

    def collect(self, **kwargs):
        return [row for rows in stream.batches(self.library, **kwargs) for row in rows]

    def test_all_formats_original_pixels_and_resume(self):
        (self.data / 'b.png').write_bytes(png(1))
        self.candidate('b.png', '', png(1), None)
        with tarfile.open(self.data / 'c.tar.gz', 'w:gz') as tar:
            for i in (3, 2):
                entry = tarfile.TarInfo(f'{i}.png')
                entry.size = len(png(i))
                tar.addfile(entry, io.BytesIO(png(i)))
                self.candidate('c.tar.gz', entry.name, png(i))
        with zipfile.ZipFile(self.data / 'a.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for i in (5, 4):
                archive.writestr(f'文字/{i}.png', png(i))
                self.candidate('a.zip', f'文字/{i}.png', png(i))
        blocks = list(stream.batches(self.library, batch=2))
        self.assertEqual([len(block) for block in blocks], [2, 2, 1])
        rows = sum(blocks, [])
        for i, row in zip([4, 5, 1, 2, 3], rows, strict=True):
            self.assertEqual(row[-2], 'PASS')
            self.assertEqual(row[-1], _tile(_grey(png(i))).tobytes())
        for start in range(len(rows) + 1):
            self.assertEqual(self.collect(start=start, batch=1), rows[start:])
        with self.assertRaises(ValueError):
            self.collect(start=6)

    def test_filter_before_payload_and_no_successful_falsey_verdict(self):
        self.candidate('a.png', '', png(1), protected=True)
        self.candidate('b.png', '', png(2), blocked=True)
        self.candidate('c.zip', 'test/p.png', png(3))
        self.candidate('d.tar.gz', 'p.png', png(4))
        self.candidate('e.zip', 'p.png', png(5))
        self.candidate('../escape.png', '', png(6))
        calls = []

        def permit(group, path, member, digest):
            calls.append(path)
            return 'HOLD'

        with patch.object(stream, '_plain', side_effect=AssertionError('opened image')):
            rows = self.collect(permit=permit)
        self.assertEqual(calls, ['d.tar.gz', 'e.zip'])
        self.assertEqual([row[-2] for row in rows], ['INVALID_LOCATOR', 'PROTECTED', 'BLOCKED', 'RESERVED', 'HOLD', 'HOLD'])
        self.assertTrue(all(row[-1] is None for row in rows))
        with self.assertRaises(ValueError):
            self.collect(permit=lambda *args: '')

    def test_low_contrast_corruption_and_links(self):
        alpha = png(1, True)
        self.candidate('a.png', '', alpha, 'LOW_CONTRAST')
        (self.data / 'a.png').write_bytes(alpha)
        self.candidate('b.png', '', b'broken')
        (self.data / 'b.png').write_bytes(b'broken')
        self.candidate('c.png', '', b'expected')
        (self.data / 'c.png').write_bytes(b'altered!')
        self.candidate('d.png', '', png(2))
        (self.data / 'd.png').symlink_to(self.data / 'a.png')
        rows = self.collect()
        self.assertEqual([row[-2] for row in rows], ['RECOVERED', 'DECODE_ERROR', 'HASH_MISMATCH', 'INVALID_LOCATOR'])
        self.assertEqual(rows[0][-1], _tile(_grey(alpha)).tobytes())

    def test_duplicate_names_and_missing_members(self):
        with warnings.catch_warnings(), zipfile.ZipFile(self.data / 'z.zip', 'w') as archive:
            warnings.simplefilter('ignore', UserWarning)
            for i in (0, 1):
                archive.writestr('x.png', png(i))
        with tarfile.open(self.data / 't.tar', 'w') as tar:
            for i in (2, 3):
                entry = tarfile.TarInfo('x.png')
                entry.size = len(png(i))
                tar.addfile(entry, io.BytesIO(png(i)))
        self.candidate('z.zip', 'x.png', png(0))
        self.candidate('t.tar', 'x.png', png(2))
        self.candidate('z.zip', 'missing.png', png(4))
        self.candidate('t.tar', 'missing.png', png(5))
        self.assertEqual([row[-2] for row in self.collect()], ['MISSING_MEMBER', 'DUPLICATE_MEMBER'] * 2)

    def test_zip64_limits_and_nonfiles(self):
        path = self.data / 'glyphs.zip'
        with patch.object(zipfile, 'ZIP64_LIMIT', 1), zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('one.png', png(7))
            archive.writestr('two.png', png(8))
            link = zipfile.ZipInfo('link.png')
            link.external_attr = 0o120777 << 16
            archive.writestr(link, b'one.png')
        self.candidate(path.name, 'one.png', png(7))
        self.candidate(path.name, 'two.png', png(8))
        self.candidate(path.name, 'link.png', b'one.png')
        with patch.object(zipfile.ZipFile, '_RealGetContents', side_effect=AssertionError('unbounded directory')):
            self.assertEqual([row[-2] for row in self.collect()], ['INVALID_MEMBER', 'PASS', 'PASS'])
