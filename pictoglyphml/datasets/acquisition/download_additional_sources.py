from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path('/mnt/i/PictoGlyph/data/research-datasets')
CATALOGUE = Path(__file__).with_name('additional_sources.json')


def load_catalogue(path=CATALOGUE):
    entries = json.loads(path.read_text(encoding='utf-8'))['sources']
    if len({entry['id'] for entry in entries}) != len(entries):
        raise ValueError('Duplicate source IDs')
    for entry in entries:
        safe_name(entry['id'])
    return {entry['id']: entry for entry in entries}


def safe_name(name):
    if not isinstance(name, str) or not name or name in {'.', '..'} or any(c in name for c in ('/', '\\', ':', '\x00')):
        raise ValueError(f'Unsafe filename: {name!r}')
    return name


def verify_checksum(path, algorithm, expected):
    digest = hashlib.new(algorithm.lower().replace('-', ''))
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest().lower() != expected.lower():
        raise ValueError(f'Publisher checksum mismatch: {path}')


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def dataverse_files(metadata):
    output = []
    for item in metadata['files']:
        data = item['dataFile']
        if item.get('restricted') is not False or data.get('restricted') is True:
            continue
        checksum = data.get('checksum', {})
        algorithm, value = checksum.get('type'), checksum.get('value')
        if not algorithm or not value:
            raise ValueError(f'Missing checksum for Dataverse file {data["id"]}')
        name = f'{int(data["id"])}-{safe_name(data["filename"])}'
        output.append(dict(name=name, url=f'https://dataverse.harvard.edu/api/access/datafile/{int(data["id"])}', algorithm=algorithm, checksum=value, size=data.get('filesize')))
    if not output:
        raise ValueError('No explicitly public Dataverse files found; review access conditions')
    return output


def download_files(entry, folder, files, core, max_mb, extract_mb):
    if len({item['name'] for item in files}) != len(files):
        raise ValueError('Duplicate download filenames')
    folder.mkdir(parents=True, exist_ok=True)
    for item in files:
        name = safe_name(item['name'])
        path = folder / name
        if item.get('size') is not None and item['size'] > max_mb * 1024 * 1024:
            raise ValueError(f'Declared size exceeds safety limit: {name}')
        if not path.exists():
            core.fetch_http(item['url'], path, max_mb * 1024 * 1024)
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Not a regular local file: {path}')
        verify_checksum(path, item['algorithm'], item['checksum'])
        core.validate_archive(path)
        record = dict(source=entry, file=item, sha256=core.sha256_file(path), bytes=path.stat().st_size)
        if name.lower().endswith('.zip'):
            extracted = folder / 'extracted'
            extracted.mkdir(exist_ok=True)
            dest = extracted / name[:-4]
            marker = folder / (name + '.acquisition.json')
            if dest.exists():
                if not marker.is_file() or json.loads(marker.read_text())['sha256'] != record['sha256']:
                    raise ValueError(f'Untracked or changed extraction: {dest}')
            else:
                stage = Path(tempfile.mkdtemp(prefix='.extracting-', dir=extracted))
                try:
                    core.extract_zip_safely(path, stage, extract_mb * 1024 * 1024)
                    stage.rename(dest)
                finally:
                    if stage.exists():
                        shutil.rmtree(stage)
            record['extracted_directory'] = str(dest)
        write_json(folder / (name + '.acquisition.json'), record)
        print(f'  VERIFIED {name}: {record["bytes"]:,} bytes', flush=True)


def acquire_hf(entry, folder, max_mb, core):
    from huggingface_hub import HfApi, snapshot_download
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / 'revision.json'
    previous = json.loads(lock.read_text()) if lock.exists() else None
    if previous and previous['repo'] != entry['repo']:
        raise ValueError('Existing revision belongs to another repository')
    revision = previous['revision'] if previous else HfApi().dataset_info(entry['repo']).sha
    info = HfApi().dataset_info(entry['repo'], revision=revision, files_metadata=True)
    sizes = [file.size for file in info.siblings]
    if any(size is None for size in sizes) or sum(sizes) > max_mb * 1024 * 1024:
        raise ValueError('Snapshot size unavailable or exceeds --max-mb; review before downloading')
    dest = folder / 'snapshot' / revision
    if not previous and dest.exists():
        raise ValueError(f'Untracked snapshot: {dest}')
    write_json(lock, dict(repo=entry['repo'], revision=revision, source=entry, declared_bytes=sum(sizes)))
    snapshot_download(repo_id=entry['repo'], repo_type='dataset', revision=revision, local_dir=dest, max_workers=2)
    files = []
    for item in info.siblings:
        path = dest / item.rfilename
        if not path.resolve().is_relative_to(dest.resolve()) or not path.is_file() or path.stat().st_size != item.size:
            raise ValueError(f'Missing or unexpected snapshot file: {item.rfilename}')
        files.append(dict(path=item.rfilename, size=item.size, sha256=core.sha256_file(path)))
    write_json(folder / 'snapshot_inventory.json', dict(source=entry, revision=revision, files=files, warning='Raw dataset snapshot only; archives and parquet require source-specific preparation.'))
    print(f'  VERIFIED size and recorded hashes for {len(files)} snapshot files', flush=True)


def acquire(entry, root, max_mb, extract_mb, core):
    folder = root / entry['group'] / entry['id']
    method = entry['method']
    if method == 'github':
        inventory = folder / 'inventory.json'
        if (folder / 'extracted').exists():
            if not inventory.is_file():
                raise ValueError(f'Untracked extracted directory: {folder}')
            previous = json.loads(inventory.read_text())
            archive = folder / safe_name(previous['archive_filename'])
            if not archive.is_file() or core.sha256_file(archive) != previous['archive_sha256']:
                raise ValueError(f'Existing archive missing or changed: {archive}')
            print(f'  SKIP existing verified archive and extraction: {folder}', flush=True)
            return
        core.download_one(entry, root, max_mb, False, True, extract_mb, False)
    elif method == 'files':
        download_files(entry, folder, entry['files'], core, max_mb, extract_mb)
    elif method == 'dataverse':
        url = 'https://dataverse.harvard.edu/api/datasets/:persistentId/versions/1.0?' + urlencode({'persistentId': entry['doi']})
        metadata = core.get_json(url)['data']
        files = dataverse_files(metadata)
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / 'publisher_metadata.json', metadata)
        download_files(entry, folder, files, core, max_mb, extract_mb)
    elif method == 'huggingface':
        acquire_hf(entry, folder, max_mb, core)
    else:
        raise ValueError('Manual source: review publisher instructions before acquisition')


def main():
    parser = argparse.ArgumentParser(description='Acquire additional research sources without modifying the existing catalogue or approving data for ML.')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--max-mb', type=int, default=102400)
    parser.add_argument('--max-extract-mb', type=int, default=102400)
    args = parser.parse_args()
    catalogue = load_catalogue()
    ids = list(dict.fromkeys(args.ids or catalogue))
    if set(ids) - set(catalogue):
        parser.error('Unknown source IDs: ' + ', '.join(sorted(set(ids) - set(catalogue))))
    if args.execute and not args.ids:
        parser.error('--execute requires explicit --ids')
    if min(args.max_mb, args.max_extract_mb) <= 0:
        parser.error('Size safety limits must be positive')
    if not args.execute:
        for key in ids:
            entry = catalogue[key]
            print(f'{key}: {entry["method"]} | {entry["licence"]} | {entry["landing"]}')
        return 0
    core = importlib.import_module(f'{__package__}.download_sources' if __package__ else 'download_sources')
    failures = []
    for key in ids:
        try:
            print(f'Acquiring {key}', flush=True)
            acquire(catalogue[key], args.root, args.max_mb, args.max_extract_mb, core)
        except Exception as exc:
            failures.append(key)
            print(f'ERROR {key}: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
    print(f'Done: {len(ids) - len(failures)} successful/skipped, {len(failures)} failed', flush=True)
    return int(bool(failures))


if __name__ == '__main__':
    sys.exit(main())
