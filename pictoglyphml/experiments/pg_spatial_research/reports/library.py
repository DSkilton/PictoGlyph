"""Inspect a local library QA snapshot without touching images or granting approval."""
import csv
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path


APPROVALS = ('training_approved', 'inference_approved', 'library_training_approved')
BULLINGER = 'overnight-images-batch2/bullingerdb'


def _sources(progress):
    sources = []
    if progress.is_file():
        with progress.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                source = {'path': row['path'], 'review_required': row.get('review_required')}
                for key in ('audited_unique_candidates', 'qa_pass'):
                    source[key] = int(row[key]) if row.get(key) else None
                for key in APPROVALS:
                    value = (row.get(key) or '').strip().lower()
                    source[key] = {'true': True, 'false': False}.get(value)
                sources.append(source)
    return sources


def _bullinger_paths(db, collections, sources):
    reviewed = {s['path'] for s in sources if s['path'].startswith(BULLINGER + '/')}
    if not reviewed or not collections.is_file():
        return []
    with collections.open(encoding='utf-8-sig', newline='') as stream:
        if not any(row['collection'] == BULLINGER for row in csv.DictReader(stream)):
            return []
    query = """
        SELECT o.path, COUNT(*), COUNT(CASE WHEN q.status='PASS' THEN 1 END)
        FROM occurrences o CROSS JOIN candidates c ON c.n=o.n AND c.sha=o.sha
        LEFT JOIN qa q ON q.sha=c.sha AND q.n=c.n
        WHERE o.path GLOB ? AND o.collection=?
        GROUP BY o.path ORDER BY COUNT(*) DESC, o.path LIMIT 10
    """
    return [dict(path=path, listed_in_source_review=path in reviewed, candidates=n, qa_pass=passed)
            for path, n, passed in db.execute(query, (BULLINGER + '/*', BULLINGER))]


def inspect_library(root: Path) -> dict:
    root = root.resolve(strict=True)
    database = (root / 'library.sqlite3').resolve(strict=True)
    progress = root / 'source-review-progress.csv'
    sources = _sources(progress)
    failures = {}
    counts = Counter()
    with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        candidates, checked = db.execute("""
            SELECT COUNT(*), COUNT(q.sha) FROM candidates c
            LEFT JOIN qa q ON q.sha=c.sha AND q.n=c.n
        """).fetchone()
        if checked != db.execute('SELECT COUNT(*) FROM qa').fetchone()[0]:
            raise ValueError('QA contains results outside the selected candidate hashes and locators')
        query = """
            SELECT o.collection, q.status, COUNT(*) FROM qa q
            LEFT JOIN occurrences o ON o.n=q.n AND o.sha=q.sha
            WHERE q.status <> 'PASS'
            GROUP BY o.collection, q.status ORDER BY COUNT(*) DESC, o.collection, q.status
        """
        for collection, status, count in db.execute(query):
            if collection is None:
                raise ValueError('Missing collection for a QA failure')
            failures.setdefault(collection, {})[status] = count
            counts[status] += count
        paths = _bullinger_paths(db, root / 'collection-review.csv', sources)
    counts['PASS'] = checked - sum(counts.values())

    return {
        'candidates': candidates,
        'qa_checked': checked,
        'qa_pending': candidates - checked,
        'qa_complete': candidates > 0 and checked == candidates,
        'qa': dict(counts),
        'failures_by_collection': failures,
        'source_review_progress': str(progress) if progress.is_file() else None,
        'source_review_rows': len(sources),
        'sources': sources,
        'source_approval_counts': {key: sum(s[key] is True for s in sources) for key in APPROVALS},
        'bullinger_paths': paths,
        'training_approved': 0,
        'note': ('Source ledger counts can overlap. QA and the top 10 Bullinger paths count each hash '
                 'once by selected locator. QA does not grant training approval.'),
    }
