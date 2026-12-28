"""P116–119. Read-only reconciliation of the historical QA, source and vector inventories."""
from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import sqlite3
import stat
import struct
import tarfile
import zipfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from pictoglyphml.configuration.ingestion import SIGLIP_EMBEDDING_DIMENSION
from pictoglyphml.embeddings.validation import valid_unit_vectors

from ..pg_extended_research.common import csv_write, json_write, sha, verify
from ..pg_spatial_research.library import HASH, HINT, MAX_BYTES, MAX_PIXELS, read_bounded, records, relative

BULK = 'library-bulk-queue-v1'
PER_BATCH = 65536
RECHECK = {'LOW_CONTRAST', 'DECODE_ERROR', 'SIZE_EXCLUDED'}
ELIGIBILITY = ('path', 'ledger_training', 'ledger_inference', 'review_required', 'prior_local_scope',
               'scope_exclusions', 'manifest_sha256', 'registered_archive_sha256', 'bulk_state', 'saved_vectors', 'next_step')
RECOVERY = ('collection', 'path', 'member', 'sha256', 'prior_status', 'decision', 'recipe', 'preview_sha256')
COLUMNS = ('occurrences', 'protected', 'blocked', 'aliases', 'candidates', 'qa_pass', 'qa_pending',
           'low_contrast', 'decode_error', 'size_excluded', 'other_flags', 'recovery_candidates')


def _plain(path):
    if path.resolve(strict=True) != path.absolute() or not path.is_file():
        raise ValueError(f'Expected a regular file with no links: {path}')
    return path


def _read(path):
    if _plain(path).stat().st_size > MAX_BYTES:
        raise ValueError(f'Oversized metadata: {path}')
    return json.loads(path.read_bytes())


def _snapshot(path):
    for suffix in ('-wal', '-journal'):
        side = Path(str(path) + suffix)
        if side.is_symlink() or side.exists() and side.stat().st_size:
            raise ValueError(f'Close the active writer before reading {path}')
    details = _plain(path).stat()
    return details.st_size, details.st_ino, details.st_mtime_ns, details.st_ctime_ns


def _connect(path):
    _snapshot(path)
    db = sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)
    db.execute('PRAGMA trusted_schema=OFF')
    db.execute('PRAGMA query_only=ON')
    db.execute('PRAGMA cache_size=-131072')
    db.execute('PRAGMA temp_store=FILE')
    return db


def _fresh(destination, names):
    if destination.absolute() != destination.resolve(strict=True) or not destination.is_dir():
        raise ValueError('Use an existing output folder without links')
    for name in names:
        for file in (destination / name, destination / (name + '.tmp')):
            if file.exists() or file.is_symlink():
                raise FileExistsError(file)


def _inventory(db):
    cursor = dict(db.execute('SELECT k,v FROM cursor'))
    if cursor.get('complete') != 1 or cursor.get('candidates') != 1:
        raise ValueError('Library indexing is incomplete')
    query = """
        SELECT o.collection,
            CASE WHEN c.sha IS NOT NULL AND (o.sha!=c.sha OR o.blocked OR p.sha IS NOT NULL) THEN 'INVALID'
                 WHEN p.sha IS NOT NULL THEN 'protected'
                 WHEN o.blocked THEN 'blocked'
                 WHEN c.sha IS NULL THEN 'aliases'
                 WHEN q.sha IS NULL THEN 'qa_pending'
                 WHEN q.n!=c.n THEN 'INVALID'
                 WHEN q.status='PASS' THEN 'qa_pass'
                 ELSE 'flag/'||q.status END category,
            COUNT(*) FROM occurrences o
        LEFT JOIN candidates c ON c.n=o.n
        LEFT JOIN protected p ON p.sha=o.sha
        LEFT JOIN qa q ON q.sha=c.sha
        GROUP BY 1,2 ORDER BY 1,2
    """
    totals = defaultdict(Counter)
    flags = Counter()
    for name, category, count in db.execute(query):
        if category == 'INVALID':
            raise ValueError('Unsafe candidate or mismatched QA locator')
        counts = totals[name]
        counts['occurrences'] += count
        if category.startswith('flag/'):
            reason = category[5:]
            flags[reason] += count
            category = reason.lower() if reason in RECHECK else 'other_flags'
        counts[category] += count
        if category not in {'aliases', 'protected', 'blocked'}:
            counts['candidates'] += count
    overall = Counter()
    for counts in totals.values():
        overall.update(counts)
    if (overall['candidates'] != db.execute('SELECT COUNT(*) FROM candidates').fetchone()[0]
            or overall['candidates'] - overall['qa_pending'] != db.execute('SELECT COUNT(*) FROM qa').fetchone()[0]):
        raise ValueError('Candidate or QA row missing its source')
    return totals, overall, dict(flags)


def _bulk(experiments, issues):
    jobs = experiments / BULK / 'jobs.sqlite3'
    data = {}
    if not jobs.exists():
        issues.append('No earlier local inference queue found')
        return data
    with closing(_connect(jobs)) as db:
        for path, digest in db.execute('SELECT path,sha256 FROM registry ORDER BY path'):
            try:
                registry = _plain(Path(path))
                verify(registry, digest)
                entries = _read(registry)['entries']
            except (ValueError, OSError, KeyError):
                issues.append(f'Cannot verify registry {path}')
                continue
            for entry in entries:
                if not isinstance(entry, dict) or entry.get('decision') != 'APPROVED_LOCAL':
                    continue
                name = entry['path']
                if not relative(name) or not HASH.fullmatch(entry.get('sha256', '')):
                    issues.append(f'Invalid registry identity for {name}')
                    continue
                scope = json.dumps(entry.get('allowed_member_prefixes', []), ensure_ascii=False)
                excluded = json.dumps(entry.get('excluded_member_prefixes', []), ensure_ascii=False)
                manifest = entry.get('member_manifest') or {}
                if manifest:
                    scope = 'Exact manifest required'
                elif not entry.get('scope_reviewed'):
                    scope = 'Scope review unclear'
                row = dict(prior_local_scope=scope, scope_exclusions=excluded, manifest_sha256=manifest.get('sha256', ''),
                           registered_archive_sha256=entry['sha256'])
                if name in data and data[name] != row:
                    row = dict(prior_local_scope='Conflicting registrations')
                    issues.append(f'Conflicting registrations for {name}')
                data[name] = row
        for name, row in data.items():
            jobs_for_source = db.execute('SELECT state,records FROM job WHERE path=?', (name,)).fetchall()
            if len(jobs_for_source) == 1:
                row.update(bulk_state=jobs_for_source[0][0], saved_vectors=jobs_for_source[0][1])
    return data


def _eligibility(config, experiments, destination):
    issues = []
    reviews = {}
    if config.get('source_review'):
        name, digest = config['source_review']
        try:
            review = _plain(Path(name))
            verify(review, digest)
            for row in records(review):
                if row['path'] in reviews:
                    raise ValueError('Duplicate source review path')
                reviews[row['path']] = dict(ledger_training=row.get('training_approved', ''),
                                            ledger_inference=row.get('inference_approved', ''),
                                            review_required=row.get('review_required', ''))
        except FileNotFoundError:
            reviews.clear()
            issues.append('Original source ledger unavailable')
    try:
        bulk = _bulk(experiments, issues)
    except (sqlite3.Error, ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        issues.append(f'Bulk registry unavailable: {exc}')
        bulk = {}
    rows = []
    for name in sorted(reviews.keys() | bulk.keys()):
        row = dict(path=name, **reviews.get(name, {}), **bulk.get(name, {}))
        if name in bulk:
            row['next_step'] = 'Reconcile earlier local scope with current archive and independent training release'
        else:
            row['next_step'] = row.get('review_required') or 'Check independent training release'
        rows.append(row)
    csv_write(destination / 'eligibility.csv', rows, ELIGIBILITY)
    return dict(reviewed_sources=len(reviews), bulk_sources=len(bulk), issues=issues)


def _preview(raw, digest):
    if hashlib.sha256(raw).hexdigest() != digest:
        return 'HASH_MISMATCH', '', ''
    try:
        with Image.open(io.BytesIO(raw)) as image:
            w, h = image.size
            if min(w, h) < 8 or w*h > MAX_PIXELS:
                return 'SIZE_EXCLUDED', '', ''
            image.verify()
        with Image.open(io.BytesIO(raw)) as image:
            original = ImageOps.exif_transpose(image)
            grey = original.convert('L')
            a, b = grey.getextrema()
            recipe = 'greyscale'
            if b - a < 5 and ('A' in original.getbands() or 'transparency' in original.info):
                rgba = original.convert('RGBA')
                for background in ('white', 'black'):
                    composite = Image.new('RGB', rgba.size, background)
                    composite.paste(rgba, mask=rgba.getchannel('A'))
                    trial = composite.convert('L')
                    low, high = trial.getextrema()
                    if high - low > b - a:
                        grey, a, b, recipe = trial, low, high, f'flatten_{background}'
            if b == a:
                return 'FLAT', '', ''
            if b - a < 5:
                grey = ImageOps.autocontrast(grey)
                recipe += '_stretch'
            grey.thumbnail((128, 128))
            return 'REVIEW_RECOVERED', recipe, hashlib.sha256(grey.tobytes()).hexdigest()
    except (OSError, ValueError, SyntaxError, OverflowError, RuntimeError, IndexError, struct.error, Image.DecompressionBombError):
        return 'DECODE_ERROR', '', ''


def _scan(path, wanted):
    """Inspect members in memory only. Duplicate names are ineligible even if one decodes."""
    results = {}

    def probe(name, size, opener):
        if name in results:
            results[name] = ('DUPLICATE_MEMBER', '', '')
            return
        digest, expected = wanted[name]
        if size != expected or not 0 < size <= MAX_BYTES:
            results[name] = ('SIZE_MISMATCH', '', '')
            return
        try:
            with opener() as stream:
                results[name] = _preview(read_bounded(stream, size), digest)
        except (OSError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile, tarfile.TarError):
            results[name] = ('READ_ERROR', '', '')

    if '' in wanted:
        if len(wanted) == 1:
            probe('', path.stat().st_size, lambda: path.open('rb'))
    elif zipfile.is_zipfile(path):
        with path.open('rb') as stream:
            directory = zipfile._EndRecData(stream)
            if not directory or directory[zipfile._ECD_SIZE] > 1024**3 or directory[zipfile._ECD_ENTRIES_TOTAL] > 5000000:
                raise ValueError('ZIP directory exceeds supported size')
        with zipfile.ZipFile(path) as source:
            for item in source.infolist():
                name = item.filename
                if name in wanted:
                    if stat.S_ISLNK(item.external_attr >> 16):
                        results[name] = ('LINK', '', '')
                    else:
                        probe(name, item.file_size, lambda: source.open(item))
    else:
        with tarfile.open(path, 'r|*') as source:
            for item in source:
                if item.name in wanted:
                    if item.isfile():
                        probe(item.name, item.size, lambda: source.extractfile(item))
                    else:
                        results[item.name] = ('LINK', '', '')
                source.members.clear()
    return results


def _recover(db, root, totals, destination):
    query = """
        SELECT o.path,o.member,o.collection,o.sha,o.bytes,q.status
        FROM qa q CROSS JOIN candidates c ON c.sha=q.sha AND c.n=q.n
        CROSS JOIN occurrences o ON o.n=c.n AND o.sha=c.sha
        LEFT JOIN protected p ON p.sha=o.sha
        WHERE q.status IN ('LOW_CONTRAST','DECODE_ERROR','SIZE_EXCLUDED')
          AND p.sha IS NULL AND o.blocked=0 ORDER BY o.path,o.member
    """
    counts = Counter()
    with (destination / 'recovery.csv').open('x', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(RECOVERY)
        for name, entries in itertools.groupby(db.execute(query), lambda r: r[0]):
            for batch in iter(lambda: list(itertools.islice(entries, PER_BATCH)), []):
                if len(batch) > 50 or sum(counts.values()) % 1000 == 0:
                    print(f'P118 · rechecking {name}', flush=True)
                wanted = {m: (digest, size) for _, m, _, digest, size, _ in batch
                          if relative(name) and (not m or relative(m)) and not HINT.search(name + '/' + m)}
                result = {}
                if wanted:
                    try:
                        result = _scan(_plain(root / name), wanted)
                    except (ValueError, OSError, EOFError, RuntimeError, struct.error, zipfile.BadZipFile, tarfile.TarError):
                        result = {}
                for _, member, collection, digest, size, status in batch:
                    outcome = result.get(member, ('UNREADABLE_LOCATOR', '', ''))
                    if wanted.get(member) != (digest, size):
                        outcome = ('INVALID_LOCATOR', '', '')
                    writer.writerow([collection, name, member, digest, status, *outcome])
                    counts[outcome[0]] += 1
                    totals[collection]['recovery_candidates'] += int(outcome[0] == 'REVIEW_RECOVERED')
    return dict(counts)


def _next_step(counts):
    if not counts['candidates']:
        return 'No eligible unique locations in this index'
    actions = []
    if counts['qa_pending']:
        actions.append('Finish original QA')
    if counts['recovery_candidates']:
        actions.append('Inspect proposed transformations')
    if counts['low_contrast'] > counts['recovery_candidates']:
        actions.append('Inspect flat images')
    if counts['decode_error'] or counts['size_excluded'] or counts['other_flags']:
        actions.append('Check formats and rejected files')
    if counts['qa_pass']:
        actions.append('Check scope, parents, near duplicates and source splits for passing files')
    return ' / '.join(actions)


def audit(library: Path, destination: Path, *, recover: bool = True) -> dict:
    library = library.absolute()
    config_path = library / 'configuration.json'
    config = _read(config_path)
    path = library / 'library.sqlite3'
    root = Path(config['data_root'])
    if not root.is_absolute() or destination.resolve().is_relative_to(root.resolve()) or destination.resolve().is_relative_to(library):
        raise ValueError('Use an absolute data root and a separate audit destination')
    _fresh(destination, ('inventory.csv', 'eligibility.csv', 'recovery.csv', 'intake.json'))
    before = _snapshot(path)
    print('P116 · counting candidates, duplicate locations and exclusions', flush=True)
    with closing(_connect(path)) as db:
        totals, overall, flags = _inventory(db)
        evidence = _eligibility(config, library.parent.parent / 'experiments', destination)
        if recover:
            recovery = _recover(db, root, totals, destination)
        else:
            recovery = {}
            csv_write(destination / 'recovery.csv', (), RECOVERY)
    if _snapshot(path) != before or _read(config_path) != config:
        raise ValueError('Library changed during audit')
    summary = dict(collections=len(totals), occurrences=overall['occurrences'], candidates=overall['candidates'],
                   protected_occurrences=overall['protected'], aliases=overall['aliases'], blocked=overall['blocked'],
                   qa_pass=overall['qa_pass'], qa_pending=overall['qa_pending'], qa_flags=flags, recovery=recovery,
                   recovery_enabled=recover, reserved_test_evaluated=False, grants_training=False, **evidence,
                   configuration_sha256=sha(config_path), inventory_sha256=config.get('inventory_sha256'))
    rows = (dict(collection=name, next_step=_next_step(counts), **{column: counts[column] for column in COLUMNS})
            for name, counts in totals.items())
    csv_write(destination / 'inventory.csv', rows, ('collection', *COLUMNS, 'next_step'))
    json_write(destination / 'intake.json', summary)
    return summary


BULK_STATUS = 'COMPLETE_LOCAL_INFERENCE_BULK'
LEGACY = {'EXPLORATORY_MULTISCRIPT_IMAGE_EMBEDDINGS', 'EXPLORATORY_ARCHIVE_IMAGE_EMBEDDINGS'}
PROFILE_FIELDS = ('model', 'revision', 'device', 'hardware', 'dtype', 'torch', 'transformers', 'numpy', 'pillow', 'encoder_sha256')


def _fingerprint(value):
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _vector_source(path, summary):
    initial = _snapshot(path)
    bulk = summary['status'] == BULK_STATUS
    digest = sha(path)
    if summary.get('training_approved') is not False or summary.get('test_evaluated', False) is not False:
        raise ValueError('Unknown scope or reserved data')
    if bulk:
        if (path.name != 'queue.sqlite3' or summary['queue_sha256'] != digest
                or summary['retrieval_approved'] is not False or summary['test_evaluated'] is not False):
            raise ValueError('Unexpected queue digest or retrieval scope')
        verify(_plain(path.with_name('skipped-images.csv')), summary['skipped_images_sha256'])
    with closing(_connect(path)) as db:
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_BYTES)
        table = 'protocol' if path.name == 'embeddings.sqlite' else 'config'
        protocol = json.loads(db.execute(f'SELECT value FROM {table} WHERE id=1').fetchone()[0])
        profile = protocol['profile']
        if (any(not profile.get(k) for k in PROFILE_FIELDS) or not HASH.fullmatch(profile['encoder_sha256'])
                or profile['model'] != 'google/siglip2-base-patch16-naflex'
                or profile['revision'] != 'b53b807d3a2d5e2b3911292f2d69e5341cdc064c'):
            raise ValueError('Invalid encoder profile')
        if bulk:
            source = protocol['source']
            if (summary['profile'] != profile or summary['protocol_sha256'] != _fingerprint(protocol)
                    or source['decision'] != 'APPROVED_LOCAL' or source['path'] != summary['source']
                    or not relative(source['path']) or not HASH.fullmatch(source['sha256'])
                    or protocol['training_approved'] is not False):
                raise ValueError('Unverified source or profile')
        elif protocol != summary['protocol']:
            raise ValueError('Unexpected legacy protocol')
        count = 0
        matrix = np.empty((512, SIGLIP_EMBEDDING_DIMENSION), dtype='<f4')
        for key, raw, vector in db.execute('SELECT sha,metadata,vector FROM records'):
            row = json.loads(raw)
            if (not HASH.fullmatch(key) or row['image_sha256'] != key or row.get('training_approved') is not False
                    or row.get('canonical_observation') is not False
                    or row.get('partition', 'unassigned') not in ('train', 'unassigned')
                    or row.get('source_partition', 'unassigned') not in ('train', 'unassigned')):
                raise ValueError('Image identity or partition mismatch')
            if bulk and (row['path'] != source['path'] or row['container_sha256'] != source['sha256']
                         or row['rights_status'] != 'LOCAL_INFERENCE_ONLY'):
                raise ValueError('Invalid provenance')
            if len(vector) != matrix.shape[1] * 4:
                raise ValueError('Unexpected vector length')
            matrix[count % len(matrix)] = np.frombuffer(vector, dtype='<f4')
            count += 1
            if not count % len(matrix) and not valid_unit_vectors(matrix, len(matrix)):
                raise ValueError('Malformed vectors')
        pending = count % len(matrix)
        if pending and not valid_unit_vectors(matrix[:pending], pending):
            raise ValueError('Malformed vectors')
        if count != summary['records'] or count != db.execute('SELECT COUNT(DISTINCT sha) FROM records').fetchone()[0]:
            raise ValueError('Unexpected record count or duplicate image')
    if initial != _snapshot(path) or _read(path.with_name('summary.json')) != summary:
        raise ValueError('Archive changed during inspection')
    return dict(path=str(path), sha256=digest, source=summary.get('source', 'multiple'), profile=profile,
                profile_sha256=_fingerprint(profile), records=count, valid=count, original_digest_verified=bulk,
                status='verified' if bulk else 'snapshot_only', training_approved=False, retrieval_approved=False)


def inspect_vectors(library: Path, destination: Path) -> dict:
    _fresh(destination, ('vector-audit.json',))
    experiments = library.absolute().parent.parent / 'experiments'
    sources, issues = [], []
    profiles = defaultdict(list)
    if destination.resolve().is_relative_to(library.absolute()) or destination.resolve().is_relative_to(experiments):
        raise ValueError('Choose an output outside the source trees')
    paths = sorted(itertools.chain(experiments.glob('*/queue.sqlite3'), experiments.glob('*/embeddings.sqlite')))
    if not paths:
        issues.append('No SQLite embedding runs found')
    for path in paths:
        try:
            summary = _read(path.with_name('summary.json'))
            if summary.get('status') not in LEGACY | {BULK_STATUS}:
                issues.append(f'Unsupported queue format: {path}')
                continue
            print(f'P119 · checking {path.parent.name}', flush=True)
            row = _vector_source(path, summary)
            sources.append(row)
            if row['status'] == 'verified' and row['records']:
                profiles[row['profile_sha256']].append(row['path'])
        except (ValueError, OSError, sqlite3.Error, AttributeError, KeyError, TypeError, IndexError) as exc:
            issues.append(f'{path}: {exc}')
    result = dict(sources=sources, matching_ready_profiles=dict(profiles), issues=issues, grants_training=False,
                  grants_retrieval=False, reserved_test_evaluated=False)
    json_write(destination / 'vector-audit.json', result)
    return result
