"""Intersect BullingerDB HTR training locators with writer-retrieval exclusions for every parent letter."""
from __future__ import annotations

import csv
import hashlib
import re
import tarfile
from contextlib import closing
from pathlib import Path

from ..pg_image_library.intake import _connect, _plain, _read, _snapshot
from ..pg_spatial_research.library import relative

SOURCE = 'overnight-images-batch2/bullingerdb'
LINES = SOURCE + '/bullingerdb-lines.tar.gz'
PAGES = SOURCE + '/bullingerdb-pages.tar.gz'
WR = SOURCE + '/bullingerdb-wr.tar.gz'
SPLITS = {
    'train.tsv': ('7261da7a05b6fe654e33dc0a0712547a', 376582, 7834),
    'freq_test.tsv': ('4ead73842bd080033e316d686bf25e56', 48197, 939),
    'nonfreq_test.tsv': ('83bb0c759a35c8c8942dc2052ae6f52b', 74443, 1529),
}
WR_MD5 = '85df0cc94ac6039cd4c261f53b7ed179'
WR_COUNTS = {'train': (4396, 2142), 'test': (16502, 8160)}
LINE = re.compile(r'(?:^|/)([0-9]+)/([0-9]+)_([0-9]+)\.(?:jpg|jpeg|png)$', re.I)
PAGE = re.compile(r'(?:^|/)([0-9]+)/([0-9]+)\.(?:jpg|jpeg|png)$', re.I)
WR_PAGE = re.compile(r'(?:^|/)(train|test)/[0-9]+_([0-9]+)_([0-9]+)\.(?:jpg|jpeg|png)$', re.I)
HEADINGS = {'image', 'path', 'filename', 'file', 'file_name', 'image_path', 'imagepath', 'img', 'image_name'}


def _id(pattern, member):
    match = pattern.search(member) if relative(member) else None
    return tuple(map(int, match.groups())) if match else None


def _htr(folder, name):
    expected, rows, letters = SPLITS[name]
    matches = [file for file in folder.rglob(name) if file.is_file()]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one {name}')
    path = _plain(matches[0])
    with path.open('rb') as file:
        fingerprint = hashlib.file_digest(file, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
    if expected != fingerprint:
        raise ValueError(f'Publisher checksum mismatch for {name}')
    keys = set()
    with path.open(encoding='utf-8-sig', newline='') as file:
        for index, row in enumerate(csv.reader(file, delimiter='\t')):
            candidates = {key for cell in row[:2] if (key := _id(LINE, cell.strip()))}
            if not index and not candidates and row and row[0].strip().casefold() in HEADINGS:
                continue
            if len(candidates) != 1 or candidates & keys:
                raise ValueError(f'Ambiguous, invalid or repeated line in {name} at row {index + 1}')
            keys.update(candidates)
    if len(keys) != rows or len({k[0] for k in keys}) != letters:
        raise ValueError(f'Unexpected publisher split size for {name}')
    return keys


def _headers(path):
    receipt = hashlib.md5(usedforsecurity=False)
    with _plain(path).open('rb') as source:
        class VerifiedStream:
            def read(self, size):
                chunk = source.read(size)
                receipt.update(chunk)
                return chunk

        checked = VerifiedStream()
        with tarfile.open(fileobj=checked, mode='r|*') as archive:
            for item in archive:
                archive.members.clear()
                if item.isfile() and Path(item.name).suffix.lower() in ('.jpg', '.jpeg', '.png'):
                    yield item.name
        while checked.read(1024 * 1024):
            pass
    if receipt.hexdigest() != WR_MD5:
        raise ValueError('Publisher checksum mismatch for writer-retrieval archive')


def _writer_pages(members):
    pages = {'train': set(), 'test': set()}
    for member in members:
        match = WR_PAGE.search(member) if relative(member) else None
        if not match:
            raise ValueError('Unexpected writer-retrieval locator')
        subset, letter, page = match.groups()
        subset = pages[subset.lower()]
        key = int(letter), int(page)
        if key in subset:
            raise ValueError('Duplicate writer-retrieval page')
        subset.add(key)
    if {k[0] for k in pages['train']} & {k[0] for k in pages['test']}:
        raise ValueError('Writer-retrieval letter overlap')
    return pages


def _complete(pages):
    return all((len(group), len({k[0] for k in group})) == WR_COUNTS[key] for key, group in pages.items())


def _writers(db, folder):
    records = db.execute('SELECT member FROM occurrences WHERE path=?', (WR,))
    indexed = _writer_pages(row[0] for row in records)
    if _complete(indexed):
        return indexed, 'inventory'
    path = folder / Path(WR).name
    if not path.is_file():
        raise ValueError('Incomplete writer-retrieval membership and publisher archive unavailable')
    with closing(_headers(path)) as members:
        pages = _writer_pages(members)
    if not _complete(pages) or any(not indexed[key] <= pages[key] for key in indexed):
        raise ValueError('Publisher writer-retrieval pages incomplete or conflicting with inventory')
    return pages, 'verified_tar_headers'


class Membership:
    def __init__(self):
        self.summary = dict(status='ABSENT', publisher='https://doi.org/10.5281/zenodo.19728926')
        self.lines = set()
        self.pages = set()
        self.writers = set()
        self.excluded = set()

    def _eligible(self, path, member):
        if path == LINES:
            return _id(LINE, member) in self.lines
        if path == PAGES:
            return _id(PAGE, member) in self.pages
        if path == WR:
            match = WR_PAGE.search(member) if relative(member) else None
            return (match and match[1].lower() == 'train'
                    and (int(match[2]), int(match[3])) in self.writers)
        return False

    def __call__(self, collection, path, member, digest):
        if digest in self.excluded:
            return 'BULLINGER_EXCLUDED_HASH'
        if 'bullinger' in path.lower() or 'bullinger' in collection.lower():
            if self.summary['status'] != 'READY':
                return 'BULLINGER_UNVERIFIED'
            if not self._eligible(path, member):
                return 'BULLINGER_OUTSIDE_TRAIN'
        return None

    def establish(self, folder, db):
        train = _htr(folder, 'train.tsv')
        freq = {k[0] for k in _htr(folder, 'freq_test.tsv')}
        rare = {k[0] for k in _htr(folder, 'nonfreq_test.tsv')}
        if freq & rare or {k[0] for k in train} & (freq | rare):
            raise ValueError('HTR parent letter overlap')
        writers, basis = _writers(db, folder)
        forbidden = freq | rare | {k[0] for k in writers['test']}
        self.lines = {k for k in train if k[0] not in forbidden}
        self.pages = {(k[0], k[1]) for k in self.lines}
        self.writers = writers['train'] & self.pages
        if not self.lines:
            raise ValueError('No HTR training letters remain after writer-retrieval exclusions')
        self.summary.update(status='READY', writer_membership=basis, eligible_letters=len({k[0] for k in self.lines}),
                            eligible_line_locators=len(self.lines), eligible_page_locators=len(self.pages),
                            eligible_writer_locators=len(self.writers), excluded_letters=len(forbidden),
                            publisher_md5={name: record[0] for name, record in SPLITS.items()})


def prepare(library: Path) -> Membership:
    """Return a split filter. Verify the split metadata, publisher evidence and indexed hash aliases."""
    library = Path(library).absolute()
    gate = Membership()
    snapshot = library / 'library.sqlite3'
    before = _snapshot(snapshot)
    with closing(_connect(snapshot)) as db:
        pattern = SOURCE + '/*'
        if not db.execute('SELECT 1 FROM occurrences WHERE path GLOB ? LIMIT 1', (pattern,)).fetchone():
            return gate
        folder = Path(_read(library / 'configuration.json')['data_root']) / SOURCE
        try:
            gate.establish(folder, db)
        except (OSError, ValueError, EOFError, tarfile.TarError, csv.Error) as exc:
            gate.summary.update(status='BLOCKED', reason=str(exc))
        blocked = gate.summary['status'] != 'READY'
        query = 'SELECT path,member,sha FROM occurrences WHERE path GLOB ?'
        for path, member, digest in db.execute(query, (pattern,)):
            if blocked or not gate._eligible(path, member):
                gate.excluded.add(digest)
        gate.summary['excluded_hashes'] = len(gate.excluded)
    if before != _snapshot(snapshot):
        raise ValueError('Bullinger source index changed during split checks')
    return gate
