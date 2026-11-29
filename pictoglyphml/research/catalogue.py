from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import shutil
import tempfile
import stat
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from pictoglyphml.monitoring.experiment import atomic_json, environment, file_sha256, utc_now, output_lock

GROUPS = {'scripts', 'translation_keys', 'context', 'trade'}
RASTER = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.gif', '.webp'}
FONTS = {'.ttf', '.otf', '.woff', '.woff2', '.ufo', '.glyphs', '.glyph', '.glif'}
ARCHIVES = {'.zip', '.gz', '.tar', '.7z', '.xz', '.bz2'}
SCHEMA = '''
CREATE TABLE datasets (source_id TEXT PRIMARY KEY, definition TEXT, definition_origin TEXT);
CREATE TABLE assets (path TEXT PRIMARY KEY, source_id TEXT, role TEXT NOT NULL, format TEXT, bytes INTEGER, mtime_ns INTEGER, sha256 TEXT, status TEXT NOT NULL, width INTEGER, height INTEGER, contrast REAL, edge_energy REAL, parquet_rows INTEGER, error TEXT);
CREATE INDEX assets_hash ON assets(sha256);
CREATE INDEX assets_source ON assets(source_id,role,format);
CREATE TABLE observations (manifest TEXT NOT NULL, row_number INTEGER NOT NULL, source_id TEXT, schema_name TEXT, label TEXT, script TEXT, language TEXT, material TEXT, region TEXT, period TEXT, representation TEXT, rights TEXT, label_status TEXT, image_reference TEXT, inferred_material TEXT, inferred_status TEXT, source_sha256 TEXT, PRIMARY KEY(manifest,row_number));
CREATE TABLE experiments (location TEXT PRIMARY KEY, run_id TEXT, state TEXT, fingerprint TEXT, started_at TEXT, updated_at TEXT, record TEXT NOT NULL, tensorboard_path TEXT);
CREATE TABLE experiment_metrics (location TEXT, partition TEXT, method TEXT, cohort TEXT, metric TEXT, value REAL);
CREATE TABLE issues (path TEXT, stage TEXT, message TEXT);
CREATE TABLE provenance_events (timestamp TEXT, event TEXT, payload TEXT);
CREATE TABLE snapshot (key TEXT PRIMARY KEY, value TEXT);
CREATE VIEW duplicate_files AS SELECT sha256, count(*) AS copies, sum(bytes) AS total_bytes FROM assets WHERE sha256 IS NOT NULL AND status='OK' AND role='source_payload' GROUP BY sha256 HAVING count(*)>1;
'''


def issue(db, path, stage, message):
    db.execute('INSERT INTO issues VALUES (?,?,?)', (str(path), stage, str(message)))


def event(db, name, **payload):
    db.execute('INSERT INTO provenance_events VALUES (?,?,?)', (utc_now(), name, json.dumps(payload, ensure_ascii=False, sort_keys=True)))


def iter_files(root, on_error):
    for directory, dirs, files in os.walk(root, followlinks=False, onerror=lambda exc: on_error(exc.filename, 'walk', exc)):
        base = Path(directory)
        for name in list(dirs):
            path = base / name
            if path.is_symlink() or name.startswith('.') or name == '__pycache__':
                dirs.remove(name)
                if path.is_symlink():
                    on_error(path, 'walk', 'Symlink directory skipped')
        dirs.sort()
        for name in sorted(files):
            path = base / name
            if name.startswith('.') or name.endswith(('.part', '.tmp', '.lock')):
                continue
            if path.is_symlink():
                on_error(path, 'walk', 'Symlink file skipped')
                continue
            yield path


def classify(path):
    parts = path.parts
    if parts[0] in GROUPS and len(parts) >= 3:
        source = parts[1]
        if len(parts) == 3 and (path.name.endswith('.acquisition.json') or path.name in {'acquisition.json', 'inventory.json', 'image_inventory.csv', 'snapshot_inventory.json', 'revision.json', 'publisher_metadata.json'}):
            return source, 'acquisition_metadata'
        if len(parts) == 3 and path.suffix.lower() in ARCHIVES:
            return source, 'archive'
        return source, 'source_payload'
    if parts[0] in {'manifests', 'enrichment', 'crops'}:
        return None, 'derived'
    return None, 'unclassified'


def definitions(db, catalogue_paths):
    for path in catalogue_paths:
        if not path.is_file():
            issue(db, path, 'catalogue', 'Source definition file absent')
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        for row in data['sources']:
            previous = db.execute('SELECT definition FROM datasets WHERE source_id=?', (row['id'],)).fetchone()
            if previous and json.loads(previous[0]) != row:
                issue(db, path, 'catalogue', f'Conflicting definition for {row["id"]}; first definition retained')
            elif not previous:
                db.execute('INSERT INTO datasets VALUES (?,?,?)', (row['id'], json.dumps(row, ensure_ascii=False), str(path)))
        event(db, 'source_catalogue_read', path=str(path), sha256=file_sha256(path))


def image_stats(path, quality):
    from PIL import Image, ImageFilter, ImageOps, ImageStat
    with Image.open(path) as image:
        width, height = image.size
        if width * height > 60_000_000:
            raise ValueError('Image exceeds 60 million pixel inspection limit')
        if not quality:
            return width, height, None, None
        grey = ImageOps.exif_transpose(image).convert('L')
        grey.thumbnail((512, 512))
        contrast = ImageStat.Stat(grey).stddev[0]
        edges = grey.filter(ImageFilter.FIND_EDGES)
        interior = edges.crop((1, 1, edges.width - 1, edges.height - 1)) if min(edges.size) > 2 else edges
        return width, height, contrast, ImageStat.Stat(interior).mean[0]


def scan_asset(db, root, path, quality):
    rel = path.relative_to(root)
    source, role = classify(rel)
    if source:
        db.execute('INSERT OR IGNORE INTO datasets(source_id) VALUES (?)', (source,))
    fmt = path.suffix.lower()
    size = mtime = digest = width = height = contrast = edge = rows = error = None
    status = 'OK'
    try:
        before = path.stat()
        if not stat.S_ISREG(before.st_mode):
            raise ValueError('Not a regular file')
        size, mtime = before.st_size, before.st_mtime_ns
        digest = file_sha256(path)
        try:
            if fmt in RASTER and role in {'source_payload', 'unclassified'}:
                width, height, contrast, edge = image_stats(path, quality)
            elif fmt == '.parquet' and role == 'source_payload':
                import pyarrow.parquet as pq
                rows = pq.ParquetFile(path).metadata.num_rows
        except Exception as exc:
            issue(db, rel, 'inspection', f'{type(exc).__name__}: {exc}')
        after = path.stat()
        if (size, mtime) != (after.st_size, after.st_mtime_ns):
            raise ValueError('File changed during scan')
    except Exception as exc:
        status, digest, error = 'ERROR', None, f'{type(exc).__name__}: {exc}'
        issue(db, rel, 'asset', error)
    db.execute('INSERT INTO assets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (rel.as_posix(), source, role, fmt, size, mtime, digest, status, width, height, contrast, edge, rows, error))


def manifest_schema(fields):
    names = set(fields or ())
    if {'gardiner_label', 'source_document', 'relative_path', 'sha256'} <= names:
        return 'mmm'
    if {'source_id', 'image_path', 'image_kind', 'link_status'} <= names:
        return 'visual_enrichment' if 'visual_material_candidate' in names else 'multiscript_images'
    if {'dataset', 'annotation_file', 'level', 'gardiner', 'status', 'image_sha256'} <= names:
        return 'egyptian_annotations'
    return None


def index_manifest(db, root, path):
    rel = path.relative_to(root).as_posix()
    expected = db.execute('SELECT sha256,status FROM assets WHERE path=?', (rel,)).fetchone()
    if expected is None or expected['status'] != 'OK':
        raise ValueError('Manifest file did not pass inventory checks')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        schema = manifest_schema(reader.fieldnames)
        if not schema or path.name.endswith('_review.csv'):
            return
        for index, row in enumerate(reader, 2):
            def get(key):
                value = row.get(key)
                return value.strip() if isinstance(value, str) and value.strip() else None
            values = (rel, index, get('source_id') or {'MEH': 'egyptian-meh', 'MuMMy': 'egyptian-mummy', 'MUMMY': 'egyptian-mummy'}.get(get('dataset')) or ('egyptian-mmm' if schema == 'mmm' else None), schema, get('gardiner_label') or (get('gardiner') if get('level') == 'sign' else None), get('script') or ('Egyptian hieroglyphs' if schema in {'mmm', 'egyptian_annotations'} else None), get('language'), get('material'), get('region'), get('period'), get('image_kind') or get('content_type') or get('level'), get('image_rights'), get('label_status') or get('status'), get('image_path') or get('relative_path'), get('visual_material_candidate'), get('visual_status'), get('visual_sha256') or get('sha256') or get('image_sha256'))
            db.execute('INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', values)
    if file_sha256(path) != expected['sha256']:
        raise ValueError('Manifest changed after inventory hashing')
    event(db, 'manifest_indexed', path=rel, schema=schema, sha256=expected['sha256'])


def index_run(db, path):
    row = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(row.get('run_id'), str) or not isinstance(row.get('state'), str):
        raise ValueError('Not a monitoring run record')
    location = str(path.resolve())
    pointer = path.with_name('tensorboard_location.json')
    tb = json.loads(pointer.read_text()).get('path') if pointer.is_file() else str(path.parent / 'tensorboard') if (path.parent / 'tensorboard').is_dir() else None
    db.execute('INSERT OR REPLACE INTO experiments VALUES (?,?,?,?,?,?,?,?)', (location, row['run_id'], row['state'], row.get('fingerprint'), row.get('started_at'), row.get('updated_at'), json.dumps(row), tb))
    db.execute('DELETE FROM experiment_metrics WHERE location=?', (location,))
    for result in row.get('results', []):
        for metric, value in result.get('metrics', {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                db.execute('INSERT INTO experiment_metrics VALUES (?,?,?,?,?,?)', (location, result.get('partition'), result.get('method'), result.get('cohort'), metric, value))


def summary(db):
    def rows(sql):
        return [dict(row) for row in db.execute(sql)]
    return {'physical_files': rows('SELECT role, count(*) AS files, sum(bytes) AS bytes FROM assets GROUP BY role'), 'source_formats': rows("SELECT source_id, format, count(*) AS files, sum(bytes) AS bytes, sum(parquet_rows) AS parquet_rows FROM assets WHERE role='source_payload' GROUP BY source_id,format"), 'exact_duplicate_groups': db.execute('SELECT count(*) FROM duplicate_files').fetchone()[0], 'duplicate_extra_copies': db.execute('SELECT coalesce(sum(copies-1),0) FROM duplicate_files').fetchone()[0], 'observations': rows('SELECT schema_name, manifest, count(*) AS rows, count(DISTINCT label) AS distinct_labels, count(material) AS material_present FROM observations GROUP BY schema_name,manifest'), 'runs': rows('SELECT state,count(*) AS runs FROM experiments GROUP BY state'), 'issues': rows('SELECT stage,count(*) AS count FROM issues GROUP BY stage'), 'warning': 'Physical files, Parquet rows and manifest observations are separate measures. Manifest rows may overlap. Exact hashes do not establish sign identity. No ML approval is implied.'}


def build_snapshot(dataset_root, research_root, catalogues=(), quality=False, run_roots=()):
    dataset_root, research_root = Path(dataset_root).resolve(), Path(research_root).resolve()
    if not dataset_root.is_dir() or research_root.is_relative_to(dataset_root) or dataset_root.is_relative_to(research_root):
        raise ValueError('Dataset and research roots must be separate non-nested directories')
    started = utc_now()
    snapshot_id = f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}_{uuid.uuid4().hex[:8]}'
    dest = research_root / 'snapshots' / snapshot_id
    dest.mkdir(parents=True, exist_ok=False)
    database = dest / 'research_catalogue.sqlite3'
    atomic_json(dest / 'status.json', {'state': 'RUNNING', 'started_at': started})
    try:
        with closing(sqlite3.connect(database)) as db:
            db.row_factory = sqlite3.Row
            db.executescript(SCHEMA)
            config = {'dataset_root': str(dataset_root), 'quality': quality, 'run_roots': [str(p) for p in run_roots], 'schema_version': 1}
            for key, value in {'id': snapshot_id, 'started_at': started, 'configuration': config, 'implementation_sha256': file_sha256(__file__), 'environment': environment()}.items():
                db.execute('INSERT INTO snapshot VALUES (?,?)', (key, json.dumps(value)))
            event(db, 'scan_started', configuration=config)
            definitions(db, catalogues)
            on_error = lambda path, stage, message: issue(db, path, stage, message)
            for index, path in enumerate(iter_files(dataset_root, on_error), 1):
                scan_asset(db, dataset_root, path, quality)
                rel = path.relative_to(dataset_root)
                if path.suffix.lower() == '.csv' and rel.parts[0] in {'manifests', 'enrichment'}:
                    try:
                        db.execute('SAVEPOINT manifest')
                        index_manifest(db, dataset_root, path)
                        db.execute('RELEASE manifest')
                    except Exception as exc:
                        db.execute('ROLLBACK TO manifest')
                        db.execute('RELEASE manifest')
                        issue(db, rel, 'manifest', exc)
                if path.name == 'run.json' and rel.parts[0] in {'manifests', 'enrichment'}:
                    try:
                        index_run(db, path)
                    except Exception as exc:
                        issue(db, rel, 'run', exc)
                if index % 1000 == 0:
                    db.commit()
                    print(f'Indexed {index:,} files', flush=True)
            for root in dict.fromkeys([research_root / 'experiments', *map(Path, run_roots)]):
                if root.is_dir():
                    for path in iter_files(root, on_error):
                        if path.name == 'run.json':
                            try:
                                index_run(db, path)
                            except Exception as exc:
                                issue(db, path, 'run', exc)
            report = summary(db)
            event(db, 'scan_finished', issues=report['issues'])
            db.commit()
            if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise RuntimeError('Catalogue integrity check failed')
        atomic_json(dest / 'summary.json', report)
        atomic_json(dest / 'status.json', {'state': 'COMPLETED', 'started_at': started, 'finished_at': utc_now(), 'database_sha256': file_sha256(database)})
        atomic_json(research_root / 'latest.json', {'snapshot_id': snapshot_id, 'database': database.relative_to(research_root).as_posix()})
        return dest
    except BaseException as exc:
        atomic_json(dest / 'status.json', {'state': 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED', 'started_at': started, 'error': str(exc)})
        raise


def open_snapshot(research_root, snapshot_id=None):
    root = Path(research_root).resolve()
    if snapshot_id is None:
        snapshot_id = json.loads((root / 'latest.json').read_text())['snapshot_id']
    if Path(snapshot_id).name != snapshot_id or snapshot_id in {'.', '..'}:
        raise ValueError('Invalid snapshot ID')
    path = root / 'snapshots' / snapshot_id
    if json.loads((path / 'status.json').read_text())['state'] != 'COMPLETED':
        raise ValueError('Snapshot is not completed')
    db = sqlite3.connect((path / 'research_catalogue.sqlite3').as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    return db


def collect_tensorboard(db, research_root):
    research_root = Path(research_root).resolve()
    config = json.loads(db.execute("SELECT value FROM snapshot WHERE key='configuration'").fetchone()[0])
    allowed = [Path(config['dataset_root']).resolve(), (research_root / 'experiments').resolve(), *[Path(p).resolve() for p in config['run_roots']]]
    central = research_root / 'tensorboard'
    central.mkdir(parents=True, exist_ok=True)
    copied, skipped = [], []
    for row in db.execute("SELECT location,run_id FROM experiments WHERE state IN ('COMPLETED','FAILED','INTERRUPTED')"):
        run_id = row['run_id']
        if Path(run_id).name != run_id or run_id in {'.', '..'}:
            skipped.append({'run_id': run_id, 'reason': 'Invalid run ID'})
            continue
        record = Path(row['location']).resolve()
        local = record.parent / 'tensorboard'
        target = central / run_id
        if not any(record.is_relative_to(root) for root in allowed) or local.is_symlink() or not local.is_dir() or target.exists():
            skipped.append({'run_id': run_id, 'reason': 'No eligible local log or destination already exists'})
            continue
        live = json.loads(record.read_text())
        if live.get('state') not in {'COMPLETED', 'FAILED', 'INTERRUPTED'} or live.get('run_id') != run_id:
            skipped.append({'run_id': run_id, 'reason': 'Run state changed'})
            continue
        stage = Path(tempfile.mkdtemp(prefix='.collect-', dir=central))
        try:
            for path in iter_files(local, lambda *args: None):
                dest = stage / path.relative_to(local)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
                if file_sha256(path) != file_sha256(dest):
                    raise ValueError(f'Log changed during copy: {path}')
            if not any(stage.rglob('events.out.tfevents.*')):
                skipped.append({'run_id': run_id, 'reason': 'No TensorBoard event files'})
                continue
            stage.rename(target)
            copied.append(run_id)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return {'copied': copied, 'skipped': skipped, 'central': str(central)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['scan', 'summary', 'export', 'collect-tensorboard'])
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--research-root', type=Path, required=True)
    parser.add_argument('--quality', action='store_true')
    parser.add_argument('--run-root', type=Path, action='append', default=[])
    parser.add_argument('--snapshot-id')
    parser.add_argument('--export-dir', type=Path)
    args = parser.parse_args()
    if args.command == 'scan':
        if not args.dataset_root:
            parser.error('--dataset-root is required for scan')
        source, target = args.dataset_root.resolve(), args.research_root.resolve()
        if not source.is_dir() or target.is_relative_to(source) or source.is_relative_to(target):
            parser.error('Dataset and research roots must be separate non-nested directories')
        acquisition = Path(__file__).resolve().parents[1] / 'datasets' / 'acquisition'
        with output_lock(args.research_root / 'catalogue'):
            dest = build_snapshot(args.dataset_root, args.research_root, [acquisition / 'sources.json', acquisition / 'additional_sources.json'], args.quality, args.run_root)
        print(f'Snapshot: {dest}', flush=True)
    else:
        with closing(open_snapshot(args.research_root, args.snapshot_id)) as db:
            if args.command == 'summary':
                print(json.dumps(summary(db), indent=2))
            elif args.command == 'collect-tensorboard':
                print(json.dumps(collect_tensorboard(db, args.research_root), indent=2))
            else:
                if not args.export_dir:
                    parser.error('--export-dir required')
                if args.dataset_root and args.export_dir.resolve().is_relative_to(args.dataset_root.resolve()):
                    parser.error('Export must not write into the source tree')
                dataset_root = Path(json.loads(db.execute("SELECT value FROM snapshot WHERE key='configuration'").fetchone()[0])['dataset_root'])
                if args.export_dir.resolve().is_relative_to(dataset_root.resolve()):
                    parser.error('Export must not write into the source tree')
                args.export_dir.mkdir(parents=True, exist_ok=False)
                for table in ('datasets', 'assets', 'observations', 'experiments', 'experiment_metrics', 'issues', 'duplicate_files'):
                    cursor = db.execute(f'SELECT * FROM {table}')
                    with (args.export_dir / f'{table}.csv').open('x', encoding='utf-8', newline='') as stream:
                        writer = csv.writer(stream)
                        writer.writerow([col[0] for col in cursor.description])
                        writer.writerows(cursor)


if __name__ == '__main__':
    main()
