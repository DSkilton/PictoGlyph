"""Read frozen preparation inventories and publish separate research reports."""
import argparse
import csv
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/mnt/i/PictoGlyph/data/research-datasets')
PREPARATION = ROOT.parent / 'research-preparation'
VALID = "status IN ('VALID','VALID_FIRST_FRAME')"


def digest(path):
    """Calculate SHA-256 without loading a file into memory."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stamp(path):
    """Record the size and timestamps of a local file."""
    path = Path(path).resolve(strict=True)
    st = path.stat()
    return {'path': str(path), 'size': st.st_size, 'mtime_ns': st.st_mtime_ns, 'ctime_ns': st.st_ctime_ns}


def readonly(path):
    """Open an existing SQLite database without changing its contents."""
    path = Path(path).resolve(strict=True)
    return sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)


@contextmanager
def inventory(database, delta=None):
    """Expose baseline rows with optional changed rows replacing matching IDs."""
    database = Path(database).resolve(strict=True)
    paths = [database] + ([Path(delta).resolve(strict=True)] if delta else [])
    if len(set(paths)) != len(paths):
        raise ValueError('Baseline and delta must differ')
    before = [stamp(p) for p in paths]
    if any(Path(str(p)+'-wal').exists() and Path(str(p)+'-wal').stat().st_size for p in paths):
        raise ValueError('Close inventory writers and checkpoint WAL before analysing')
    conn = readonly(database)
    try:
        conn.execute('BEGIN')
        if delta:
            conn.execute('ATTACH DATABASE ? AS updates', (paths[1].as_uri()+'?mode=ro',))
            origin = conn.execute("SELECT value FROM updates.settings WHERE key='baseline_stamp'").fetchone()
            if not origin or json.loads(origin[0]) != before[0]:
                raise ValueError('Delta was not created against this exact baseline stamp')
            conn.execute('CREATE TEMP VIEW inventory_images AS SELECT * FROM main.images b WHERE NOT EXISTS (SELECT 1 FROM updates.images d WHERE d.id=b.id) UNION ALL SELECT * FROM updates.images')
        else:
            conn.execute('CREATE TEMP VIEW inventory_images AS SELECT * FROM main.images')
        conn.execute('PRAGMA query_only=ON')
        yield conn, before
        if [stamp(p) for p in paths] != before:
            raise ValueError('Inventory changed during analysis; report is not complete')
    finally:
        conn.close()


def new_output(output, *inputs):
    """Create a new report directory without overwriting or nesting in inputs."""
    output = Path(output).resolve()
    protected = [ROOT.resolve(), PREPARATION.resolve()]
    for p in inputs:
        if p is not None:
            p = Path(p).resolve()
            protected.append(p if p.is_dir() else p.parent)
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError('Output must be separate from source data and inventories')
    output.mkdir(parents=True, exist_ok=False)
    return output


def write_csv(path, columns, rows):
    """Write records as a streaming CSV export."""
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def finish(output, figures, title, notes, summary):
    """Publish figures and a manifest with checksums and explicit approval state."""
    figures.write_report(title, notes)
    summary = dict(summary, created_utc=datetime.now(timezone.utc).isoformat(), trainingDataApproved=False, databaseImportApproved=False)
    summary['output_hashes'] = {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != 'summary.json'}
    (output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def database_arguments(parser):
    """Add standard inventory input and output arguments."""
    parser.add_argument('--database', type=Path, default=PREPARATION/'preparation.sqlite3')
    parser.add_argument('--delta', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    return parser


def source_counts(conn):
    """Summarise valid and held image records without inferring script labels."""
    return list(conn.execute(f'''SELECT source,count(*),sum(CASE WHEN {VALID} THEN 1 ELSE 0 END),sum(CASE WHEN {VALID} AND (width<16 OR height<16) THEN 1 ELSE 0 END),sum(CASE WHEN {VALID} AND contrast<5 THEN 1 ELSE 0 END) FROM inventory_images GROUP BY source ORDER BY source'''))
