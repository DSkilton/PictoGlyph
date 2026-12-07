"""Acquire pinned research data snapshots without importing or executing source data."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener

ROOT = Path('/mnt/i/PictoGlyph/data/research-datasets/ancient-batch3')
HF_SOURCES = {
    'paleo-hebrew': 'mr3vial/paleo-hebrew-seals-unambiguous-v2',
    'egyptian-segmentation': 'AhmedElTaher/Egyptian_Hieroglyphic_Signs_Segmentation_with_Orientation',
}
DEEPSCRIBE_URL = 'https://ochre.lib.uchicago.edu/deepscribe/deepscribe_2023_02_04_public.tar.gz'
DEEPSCRIBE_TERMS = 'https://github.com/uchicago-digitalculture-webdev/deepscribe/blob/main/DATASET_LICENSE.md'
GIB = 1024 ** 3


def now():
    """Return the current time in UTC."""
    return datetime.now(timezone.utc).isoformat()


def file_hash(path, algorithm='sha256', git_blob=False):
    """Hash the bytes without loading a large file into memory."""
    digest = hashlib.new(algorithm)
    if git_blob:
        digest.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path(root, name):
    """Reject unsafe paths and symlinks before writing or verifying data."""
    if not isinstance(name, str) or not name or '\\' in name or ':' in name or '\x00' in name:
        raise ValueError(f'Unsafe source filename: {name!r}')
    parts = name.split('/')
    if any(part in ('', '.', '..') for part in parts) or PurePosixPath(name).is_absolute():
        raise ValueError(f'Unsafe source filename: {name!r}')
    target = root.joinpath(*parts)
    if any(p.is_symlink() for p in (target, *target.parents)):
        raise ValueError(f'Symlinked path: {target}')
    return target


def write_json(path, data):
    """Create a manifest only after the acquisition has been verified."""
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def available_space(root, required):
    """Check free space on the destination filesystem."""
    parent = root
    while not parent.exists():
        parent = parent.parent
    if shutil.disk_usage(parent).free < required:
        raise OSError(f'Insufficient disk space for {required:,} bytes')


def plan_hf(repo, revision=None, api=None):
    """Resolve the repository revision and enumerate source files and checksums."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    info = api.dataset_info(repo, revision=revision, files_metadata=True)
    commit = info.sha
    if not isinstance(commit, str) or not re.fullmatch(r'[a-fA-F0-9]{40}', commit):
        raise ValueError('The dataset did not resolve to a commit SHA')
    records = []
    seen = set()
    for item in info.siblings or []:
        name = item.rfilename
        safe_path(Path('/'), name)
        if name in seen or name == 'acquisition-manifest.json' or name.startswith('.cache/'):
            raise ValueError(f'Unexpected or duplicate file path: {name}')
        seen.add(name)
        size = item.size
        if not isinstance(size, int) or size < 0:
            raise ValueError(f'Missing source size: {name}')
        lfs = getattr(item, 'lfs', None)
        digest = getattr(lfs, 'sha256', None) if lfs else None
        blob = getattr(item, 'blob_id', None) if not lfs else None
        records.append({'path': name, 'bytes': size, 'publisher_sha256': digest, 'publisher_git_blob_sha1': blob})
    if not records:
        raise ValueError('No files returned by the repository')
    card = getattr(info, 'card_data', None)
    licence = getattr(card, 'license', None) if card else None
    return {'repository': repo, 'revision': commit, 'source': f'https://huggingface.co/datasets/{repo}', 'declared_licence': licence, 'gated': getattr(info, 'gated', None), 'files': records, 'bytes': sum(r['bytes'] for r in records)}


def verify_file(path, record):
    """Check file size, local SHA-256 and available publisher checksums."""
    if not path.is_file() or path.stat().st_size != record['bytes']:
        raise ValueError(f'File size mismatch: {path}')
    digest = file_hash(path)
    expected = record.get('publisher_sha256')
    blob = record.get('publisher_git_blob_sha1')
    if expected and digest.lower() != expected.lower():
        raise ValueError(f'Publisher SHA-256 mismatch: {path}')
    if blob and file_hash(path, 'sha1', git_blob=True).lower() != blob.lower():
        raise ValueError(f'Publisher Git blob mismatch: {path}')
    return {**record, 'sha256': digest, 'publisher_checksum_verified': bool(expected or blob)}


def acquire_hf(plan, output, max_bytes, downloader=None):
    """Save the exact repository revision, including original image and annotation files."""
    if plan['bytes'] > max_bytes:
        raise ValueError('Dataset exceeds the configured download limit')
    if downloader is None:
        from huggingface_hub import hf_hub_download
        downloader = hf_hub_download
    output = Path(output).absolute()
    safe_path(output.parent, output.name)
    manifest_path = output / 'acquisition-manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['repository'] != plan['repository'] or manifest['revision'] != plan['revision']:
            raise ValueError('Existing snapshot belongs to a different source')
        prior = {r['path']: r for r in manifest['files']}
        if set(prior) != {r['path'] for r in plan['files']}:
            raise ValueError('Existing manifest differs from source plan')
        for record in plan['files']:
            result = verify_file(safe_path(output, record['path']), record)
            if result['sha256'] != prior[record['path']]['sha256']:
                raise ValueError('Existing snapshot file changed: ' + record['path'])
        return manifest
    available_space(output, plan['bytes'])
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for record in plan['files']:
        path = safe_path(output, record['path'])
        print('Acquiring:', record['path'], flush=True)
        saved = Path(downloader(repo_id=plan['repository'], repo_type='dataset', revision=plan['revision'], filename=record['path'], local_dir=output))
        if saved.resolve() != path.resolve():
            raise ValueError('Unexpected download path')
        records.append(verify_file(path, record))
    manifest = {**plan, 'files': records, 'retrieved_at_utc': now(), 'rights_status': 'USER_REVIEWED_SOURCE_TERMS_NOT_TRAINING_APPROVAL', 'trainingDataApproved': False, 'databaseImportApproved': False}
    write_json(manifest_path, manifest)
    return manifest


class PublisherRedirect(HTTPRedirectHandler):
    """Keep the archive request on its original HTTPS host."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != 'https' or target.netloc != 'ochre.lib.uchicago.edu':
            raise ValueError('Unexpected publisher redirect: ' + newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def acquire_deepscribe(output, permission_file, max_bytes, opener=None):
    """Acquire the public archive only after the user records research permission."""
    permission_file = Path(permission_file)
    if not permission_file.is_file() or permission_file.stat().st_size == 0:
        raise ValueError('A non-empty local record of express research permission is required')
    permission_hash = file_hash(permission_file)
    output = Path(output).absolute()
    safe_path(output.parent, output.name)
    archive = safe_path(output, DEEPSCRIBE_URL.rsplit('/', 1)[-1])
    manifest_path = output / 'acquisition-manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['permission_record_sha256'] != permission_hash or manifest['source'] != DEEPSCRIBE_URL or file_hash(archive) != manifest['sha256']:
            raise ValueError('Existing archive or permission record differs')
        return manifest
    if archive.exists():
        raise FileExistsError('Archive exists without a manifest; inspect it before proceeding')
    output.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(archive.name + '.' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.part')
    opener = opener or build_opener(PublisherRedirect())
    digest = hashlib.sha256()
    count = 0
    request = Request(DEEPSCRIBE_URL, headers={'User-Agent': 'PictoGlyph academic research acquisition', 'Accept-Encoding': 'identity'})
    with opener.open(request, timeout=120) as response:
        expected = response.headers.get('Content-Length')
        expected = int(expected) if expected is not None else None
        if expected is not None and (expected <= 0 or expected > max_bytes):
            raise ValueError('Archive size exceeds configured limit or is empty')
        available_space(output, expected if expected is not None else max_bytes)
        with partial.open('xb') as stream:
            for block in iter(lambda: response.read(1024 * 1024), b''):
                if count == 0 and not block.startswith(b'\x1f\x8b'):
                    raise ValueError('Expected gzip archive, not HTML or another response')
                count += len(block)
                if count > max_bytes:
                    raise ValueError('Archive exceeded configured limit')
                digest.update(block)
                stream.write(block)
                if count // (256 * 1024 ** 2) != (count - len(block)) // (256 * 1024 ** 2):
                    print(f'{count / GIB:.2f} GiB downloaded', flush=True)
    if not count or (expected is not None and count != expected):
        raise ValueError('Empty or incomplete archive')
    partial.rename(archive)
    manifest = {'source': DEEPSCRIBE_URL, 'terms_url': DEEPSCRIBE_TERMS, 'permission_record_sha256': permission_hash, 'rights_status': 'USER_SUPPLIED_PERMISSION_RECORD_NOT_INDEPENDENTLY_VERIFIED', 'archive': archive.name, 'bytes': count, 'sha256': digest.hexdigest(), 'publisher_checksum_verified': False, 'retrieved_at_utc': now(), 'trainingDataApproved': False, 'databaseImportApproved': False}
    write_json(manifest_path, manifest)
    return manifest


def main():
    """Preview the source or acquire one dataset with explicit rights acknowledgement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=[*HF_SOURCES, 'deepscribe'])
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--revision', help='Optional Hugging Face commit or branch')
    parser.add_argument('--max-gib', type=float, default=20)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--accept-source-terms', action='store_true')
    parser.add_argument('--permission-file', type=Path)
    args = parser.parse_args()
    if not 0 < args.max_gib <= 1000:
        parser.error('--max-gib must be greater than zero and at most 1000')
    limit = int(args.max_gib * GIB)
    if args.source == 'deepscribe':
        print(DEEPSCRIBE_URL, '\nTerms:', DEEPSCRIBE_TERMS)
        if not args.execute:
            print('Express permission required; preview only.')
            return
        if not args.permission_file or not args.accept_source_terms:
            parser.error('--permission-file and --accept-source-terms are required after obtaining express permission')
        result = acquire_deepscribe(args.output / 'deepscribe', args.permission_file, limit)
    else:
        plan = plan_hf(HF_SOURCES[args.source], args.revision)
        print(json.dumps(plan, indent=2, default=str), flush=True)
        if not args.execute:
            return
        if not args.accept_source_terms:
            parser.error('Review the source dataset card and image rights, then pass --accept-source-terms')
        result = acquire_hf(plan, args.output / args.source / 'snapshot' / plan['revision'], limit)
    print(json.dumps({k: v for k, v in result.items() if k != 'files'}, indent=2, default=str))


if __name__ == '__main__':
    main()
