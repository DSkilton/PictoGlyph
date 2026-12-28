"""Read selected, permitted development images in a stable order without unpacking archives."""
from __future__ import annotations

import inspect
import itertools
import sqlite3
import stat
import struct
import tarfile
import zipfile
import zlib
from contextlib import closing, contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from ..pg_image_library.additional import _tile
from ..pg_image_library.intake import RECHECK, _connect, _plain, _read, _snapshot
from ..pg_spatial_research.library import HASH, HINT, MAX_BYTES, MAX_PIXELS, read_bounded, relative

BAD_ARCHIVE = (ValueError, OSError, EOFError, RuntimeError, tarfile.TarError, zipfile.BadZipFile, struct.error, zlib.error)
TAR = ('.tar', '.tar.gz', '.tgz', '.tar.bz2', '.tbz', '.tbz2', '.tar.xz', '.txz')
CENTRAL = struct.Struct(zipfile.structCentralDir)
FIELDS = struct.Struct('<HHIIQQ')
EXTRA_CRC = len(inspect.signature(zipfile.ZipInfo._decodeExtra).parameters) == 2


@contextmanager
def _scratch():
    with closing(sqlite3.connect('')) as db:
        db.execute('PRAGMA journal_mode=OFF')
        db.execute('PRAGMA temp_store=FILE')
        db.execute('PRAGMA cache_size=-49152')
        yield db


def _entries(file, count, end, shift):
    for _ in range(count):
        header = CENTRAL.unpack(file.read(CENTRAL.size))
        if header[0] != zipfile.stringCentralDir or header[15] != 0:
            raise ValueError('Invalid or split ZIP')
        name_size, extra_size, comment_size = header[12:15]
        raw = file.read(name_size)
        name = raw.decode('utf8' if header[5] & 0x800 else 'cp437')
        info = zipfile.ZipInfo(name)
        info.CRC, info.compress_size, info.file_size = header[9:12]
        info.header_offset = header[18]
        info.extra = file.read(extra_size)
        if info.extra:
            if EXTRA_CRC:
                info._decodeExtra(zlib.crc32(raw))
            else:
                info._decodeExtra()
        if comment_size:
            file.seek(comment_size, 1)
        offset = shift + info.header_offset
        if not 0 <= offset < end or '\x00' in name:
            raise ValueError('Invalid ZIP member offset or name')
        attrs = FIELDS.pack(header[5], header[6], header[17], info.CRC, info.compress_size, info.file_size)
        yield offset, info.filename, name if info.filename != name else None, attrs
    if file.tell() != end:
        raise ValueError('Unexpected ZIP directory size')


class _DiskZip(zipfile.ZipFile):
    """Use a temporary directory index while retaining ZipFile's header, extent and CRC checks."""

    def __init__(self, path, db):
        self.index = db
        super().__init__(path, 'r')

    def _RealGetContents(self):
        record = zipfile._EndRecData(self.fp)
        if record is None:
            raise ValueError('Missing ZIP directory')
        size, count = record[zipfile._ECD_SIZE], record[zipfile._ECD_ENTRIES_TOTAL]
        if size > 2 * 1024**3 or count > 10_000_000 or record[zipfile._ECD_DISK_NUMBER]:
            raise ValueError('Unsupported ZIP directory')
        end = record[zipfile._ECD_LOCATION]
        if record[zipfile._ECD_SIGNATURE] == zipfile.stringEndArchive64:
            self.fp.seek(end)
            if self.fp.read(4) == zipfile.stringEndArchive:
                end -= zipfile.sizeEndCentDir64 + zipfile.sizeEndCentDir64Locator
        self.start_dir = end - size
        shift = self.start_dir - record[zipfile._ECD_OFFSET]
        if shift < 0:
            raise ValueError('Invalid ZIP start')
        self.fp.seek(self.start_dir)
        self.index.execute('CREATE TABLE files(pos INTEGER PRIMARY KEY, name TEXT, literal TEXT, facts BLOB)')
        try:
            self.index.executemany('INSERT INTO files VALUES (?,?,?,?)', _entries(self.fp, count, end, shift))
        except sqlite3.IntegrityError as exc:
            raise ValueError('Overlapping ZIP locations') from exc
        self.index.execute('CREATE INDEX file_name ON files(name)')

    def lookup(self, name):
        query = """SELECT pos,literal,facts,(SELECT min(pos) FROM files WHERE pos>f.pos)
                   FROM files f WHERE name=? LIMIT 2"""
        rows = self.index.execute(query, (name,)).fetchall()
        if not rows:
            return None, 'MISSING_MEMBER'
        if len(rows) != 1:
            return None, 'DUPLICATE_MEMBER'
        offset, literal, facts, boundary = rows[0]
        info = zipfile.ZipInfo(literal or name)
        info.filename = name
        info.header_offset = offset
        info._end_offset = self.start_dir if boundary is None else boundary
        info.flag_bits, info.compress_type, info.external_attr, info.CRC, info.compress_size, info.file_size = FIELDS.unpack(facts)
        if stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG) or info.is_dir():
            return None, 'INVALID_MEMBER'
        if info.flag_bits & 1:
            return None, 'ENCRYPTED'
        return info, None


def _decode(raw, digest, previous):
    if sha256(raw).hexdigest() != digest:
        return 'HASH_MISMATCH', None
    try:
        with Image.open(BytesIO(raw)) as image:
            if min(image.size) < 8 or image.width * image.height > MAX_PIXELS:
                return 'SIZE_EXCLUDED', None
            if previous != 'PASS':
                image.verify()
                with Image.open(BytesIO(raw)) as fresh:
                    original = ImageOps.exif_transpose(fresh)
            else:
                original = ImageOps.exif_transpose(image)
        transparent = 'A' in original.getbands() or 'transparency' in original.info
        if transparent:
            rgba = original.convert('RGBA')
            grey = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('L')
        else:
            grey = original.convert('L')
        low, high = grey.getextrema()
        if transparent and high - low < 5:
            dark = Image.alpha_composite(Image.new('RGBA', rgba.size, 'black'), rgba).convert('L')
            minimum, maximum = dark.getextrema()
            if maximum - minimum > high - low:
                grey = dark
        tile = _tile(grey)
        if tile is None:
            return 'FLAT', None
        status = 'RECOVERED' if previous in RECHECK or high - low < 5 else 'PASS'
        return status, tile.tobytes()
    except (OSError, ValueError, SyntaxError, EOFError, OverflowError, RuntimeError, IndexError, struct.error,
            Image.DecompressionBombError):
        return 'DECODE_ERROR', None


def _load(opener, size, digest, expected, previous):
    if size != expected:
        return 'SIZE_MISMATCH', None
    try:
        with opener() as file:
            raw = read_bounded(file, size)
    except BAD_ARCHIVE:
        return 'READ_ERROR', None
    return _decode(raw, digest, previous)


def _tar_results(path, rows):
    for first in rows:
        n, digest, group, _, member, _, _, reason = first
        if not reason:
            break
        yield n, digest, group, member, reason, None
    else:
        return
    rows = itertools.chain((first,), rows)
    with _scratch() as db:
        db.execute("""CREATE TABLE targets(member TEXT,n INTEGER,sha TEXT,collection TEXT,bytes INTEGER,prior TEXT,
                      status TEXT,seen INTEGER DEFAULT 0,tile BLOB,PRIMARY KEY(member,n)) WITHOUT ROWID""")
        db.executemany("INSERT INTO targets(member,n,sha,collection,bytes,prior,status) VALUES(?,?,?,?,?,?,?)",
                       ((m, n, digest, group, size, prior, reason) for n, digest, group, _, m, size, prior, reason in rows))
        if db.execute('SELECT 1 FROM targets WHERE status IS NULL LIMIT 1').fetchone():
            try:
                with tarfile.open(_plain(path), 'r|*') as archive:
                    for item in archive:
                        archive.members.clear()
                        row = db.execute('SELECT sha,bytes,prior,seen,status FROM targets WHERE member=?', (item.name,)).fetchone()
                        if row is None:
                            continue
                        digest, expected, prior, seen, reason = row
                        if seen:
                            status, tile = 'DUPLICATE_MEMBER', None
                        elif reason:
                            continue
                        elif not item.isfile() or item.issparse():
                            status, tile = 'INVALID_MEMBER', None
                        else:
                            status, tile = _load(lambda: archive.extractfile(item), item.size, digest, expected, prior)
                        db.execute('UPDATE targets SET status=?,tile=?,seen=1 WHERE member=?', (status, tile, item.name))
            except BAD_ARCHIVE as exc:
                reason = 'MISSING_FILE' if isinstance(exc, FileNotFoundError) else 'ARCHIVE_ERROR'
                db.execute('UPDATE targets SET status=?, tile=NULL WHERE seen=1 OR status IS NULL', (reason,))
        query = """SELECT n,sha,collection,member,coalesce(status,'MISSING_MEMBER'),tile FROM targets ORDER BY member,n"""
        yield from db.execute(query)


def _zip_results(path, rows):
    with _scratch() as db:
        archive = None
        error = None
        try:
            for n, digest, group, _, member, size, prior, reason in rows:
                tile = None
                if not reason and not archive and not error:
                    try:
                        archive = _DiskZip(_plain(path), db)
                    except BAD_ARCHIVE as exc:
                        error = 'MISSING_FILE' if isinstance(exc, FileNotFoundError) else 'ARCHIVE_ERROR'
                reason = reason or error
                if not reason:
                    item, reason = archive.lookup(member)
                    if item is not None:
                        reason, tile = _load(lambda: archive.open(item), item.file_size, digest, size, prior)
                yield n, digest, group, member, reason, tile
        finally:
            if archive is not None:
                archive.close()


def _reason(row, permit):
    n, digest, group, path, member, size, previous, actual, blocked, protected, qa_n, ambiguous = row
    if protected:
        return 'PROTECTED'
    if blocked:
        return 'BLOCKED'
    if actual != digest or not HASH.fullmatch(digest) or qa_n is not None and n != qa_n:
        return 'INVALID_LOCATOR'
    if not relative(path) or member and not relative(member) or '\x00' in path + member:
        return 'INVALID_LOCATOR'
    if HINT.search(path + '/' + member):
        return 'RESERVED'
    if ambiguous:
        return 'DUPLICATE_MEMBER'
    if not 0 < size <= MAX_BYTES:
        return 'SIZE_EXCLUDED'
    if previous not in (None, 'PASS') and previous not in RECHECK:
        return previous if previous and previous != 'RECOVERED' else 'QA_EXCLUDED'
    if permit is not None:
        reason = permit(group, path, member, digest)
        if reason is not None and (not isinstance(reason, str) or not reason.strip() or reason in ('PASS', 'RECOVERED')):
            raise ValueError('Expected a non-empty exclusion reason or None')
        return reason


def _selected(db, start, permit):
    query = """SELECT o.n,c.sha,o.collection,o.path,o.member,o.bytes,q.status,o.sha,o.blocked,p.sha,q.n,
                      EXISTS(SELECT 1 FROM occurrences a WHERE a.path=o.path AND a.member=o.member AND a.n<>o.n)
               FROM occurrences o CROSS JOIN candidates c ON c.n=o.n
               LEFT JOIN protected p ON p.sha=c.sha LEFT JOIN qa q ON q.sha=c.sha
               ORDER BY o.path,o.member,o.n LIMIT -1 OFFSET ?"""
    for row in db.execute(query, (start,)):
        yield (*row[:7], _reason(row, permit))


def _results(root, selected):
    for path, group in itertools.groupby(selected, key=lambda row: row[3]):
        source = root / path
        filename = path.casefold()
        if filename.endswith(('.zip',) + TAR):
            reader = _zip_results if filename.endswith('.zip') else _tar_results
            for n, digest, collection, member, status, tile in reader(source, group):
                yield n, digest, collection, path, member, status, tile
        else:
            for n, digest, collection, _, member, size, previous, reason in group:
                tile = None
                if member:
                    reason = reason or 'UNSUPPORTED_ARCHIVE'
                if reason is None:
                    try:
                        actual_size = _plain(source).stat().st_size
                        reason, tile = _load(lambda: source.open('rb'), actual_size, digest, size, previous)
                    except FileNotFoundError:
                        reason = 'MISSING_FILE'
                    except (OSError, ValueError, RuntimeError):
                        reason = 'INVALID_LOCATOR'
                yield n, digest, collection, path, member, reason, tile


def batches(library, *, batch=8192, start=0, permit=None):
    """Emit lists of (n, sha, collection, path, member, status, bytes | None), counting skips for resume."""
    if type(batch) is not int or batch < 1 or type(start) is not int or start < 0:
        raise ValueError('Expected positive batch size and non-negative start')
    library = Path(library).absolute()
    path = library / 'library.sqlite3'
    config = _read(library / 'configuration.json')
    root = Path(config['data_root'])
    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError('Use the original absolute image root')
    initial = _snapshot(path)
    with closing(_connect(path)) as db:
        state = dict(db.execute('SELECT k,v FROM cursor'))
        if state.get('complete') != 1 or state.get('candidates') != 1:
            raise ValueError('Finish the original library index before streaming')
        expected = db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0]
        if start > expected:
            raise ValueError('Resume offset exceeds candidate count')
        processed = start
        with closing(_results(root, _selected(db, start, permit))) as rows:
            while block := list(itertools.islice(rows, batch)):
                processed += len(block)
                if _snapshot(path) != initial:
                    raise ValueError('Library changed during processing')
                yield block
        if processed != expected or _read(library / 'configuration.json') != config or _snapshot(path) != initial:
            raise ValueError('Incomplete or changed library snapshot')
