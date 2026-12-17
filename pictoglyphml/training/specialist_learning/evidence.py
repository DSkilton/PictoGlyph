import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


SCHEMA = '''
CREATE TABLE IF NOT EXISTS run(id TEXT PRIMARY KEY, configuration TEXT NOT NULL, metrics TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS prediction(id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES run(id), sample_id TEXT NOT NULL, expected TEXT NOT NULL, predicted TEXT NOT NULL, score REAL NOT NULL, image_path TEXT NOT NULL, release_hash TEXT NOT NULL, crop_hash TEXT NOT NULL, UNIQUE(run_id,sample_id));
CREATE TABLE IF NOT EXISTS review(id INTEGER PRIMARY KEY, prediction_id INTEGER NOT NULL REFERENCES prediction(id), reviewer TEXT NOT NULL, decision TEXT NOT NULL, corrected_label TEXT, evidence TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS similarity(run_id TEXT NOT NULL REFERENCES run(id), query_id TEXT NOT NULL, reference_id TEXT NOT NULL, cosine REAL NOT NULL, PRIMARY KEY(run_id,query_id,reference_id));
CREATE VIEW IF NOT EXISTS graph_edges AS
 SELECT 'run:'||run_id AS source, 'made_prediction' AS relation, 'prediction:'||id AS target FROM prediction
 UNION ALL SELECT 'prediction:'||id, 'concerns', 'sample:'||release_hash||':'||sample_id FROM prediction
 UNION ALL SELECT 'review:'||id, 'reviews', 'prediction:'||prediction_id FROM review
 UNION ALL SELECT 'sample:'||query_id, 'candidate_similarity:'||run_id, 'sample:'||reference_id FROM similarity;
'''


@contextmanager
def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    db.execute('PRAGMA journal_mode=WAL')
    db.executescript(SCHEMA)
    try:
        with db:
            yield db
    finally:
        db.close()


def record_run(path, run_id, configuration, metrics, errors=(), similarities=()):
    with connect(path) as db:
        db.execute('INSERT INTO run VALUES(?,?,?)', (run_id, json.dumps(configuration, sort_keys=True), json.dumps(metrics, allow_nan=False)))
        db.executemany('INSERT INTO prediction(run_id,sample_id,expected,predicted,score,image_path,release_hash,crop_hash) VALUES(?,?,?,?,?,?,?,?)', [(run_id, *row) for row in errors])
        db.executemany('INSERT INTO similarity VALUES(?,?,?,?)', [(run_id, *row) for row in similarities])


def reviews_for_release(path, release_hash):
    with connect(path) as db:
        rows = db.execute('''SELECT p.sample_id,p.crop_hash,r.* FROM review r JOIN prediction p ON p.id=r.prediction_id WHERE p.release_hash=? ORDER BY r.id''', (release_hash,)).fetchall()
    return [dict(row) for row in rows]


def append_review(path, prediction_id, reviewer, decision, corrected_label, evidence):
    reviewer, evidence = reviewer.strip(), evidence.strip()
    if decision not in {'confirm_label', 'correct_label', 'ambiguous', 'segmentation_issue'} or not reviewer or not evidence:
        raise ValueError('Reviewer, valid decision and evidence are required')
    if decision == 'correct_label' and not (corrected_label or '').strip():
        raise ValueError('Corrected identity required')
    if decision != 'correct_label' and corrected_label is not None:
        raise ValueError('Unexpected corrected identity')
    with connect(path) as db:
        if not db.execute('SELECT 1 FROM prediction WHERE id=?', (prediction_id,)).fetchone():
            raise KeyError(prediction_id)
        return db.execute('INSERT INTO review(prediction_id,reviewer,decision,corrected_label,evidence) VALUES(?,?,?,?,?)', (prediction_id, reviewer, decision, corrected_label, evidence)).lastrowid
