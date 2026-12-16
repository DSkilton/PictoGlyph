"""Resume a prepared sign-review queue with durable, local-only saves."""
from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import pg_observation_review_import as importer

DECISIONS = {'SINGLE_SIGN', 'MULTIPLE_SIGNS', 'IRRELEVANT', 'UNCERTAIN'}
MAX_REQUEST = 64 * 1024


def encode(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2).encode('utf-8') + b'\n'


def atomic_write(path, data):
    fd, name = tempfile.mkstemp(prefix='.review-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                os.fsync(directory)
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.ENOTSUP):
                    raise
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class ReviewStore:
    def __init__(self, pack):
        self.pack = Path(pack).resolve(strict=True)
        raw = (self.pack / 'manifest.json').read_bytes()
        self.manifest_hash = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        if manifest['status'] != 'REVIEW_QUEUE_NOT_TRAINING':
            raise ValueError('Not a sign review queue')
        self.rows = {r['record_id']: r for r in manifest['records']}
        if not self.rows or len(self.rows) != len(manifest['records']):
            raise ValueError('Empty queue or repeated record IDs')
        self.path = self.pack / 'reviews.json'
        self.backup = self.pack / 'reviews.previous.json'
        self.lock = (self.pack / '.review-workspace.lock').open('a+b')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.read()
        except BaseException:
            self.lock.close()
            raise

    def close(self):
        self.lock.close()

    def read(self):
        if self.path.is_symlink() or self.backup.is_symlink():
            raise ValueError('Review files cannot be symlinks')
        raw = self.path.read_bytes() if self.path.exists() else encode({'manifestSha256': self.manifest_hash, 'reviews': []})
        value = json.loads(raw)
        if value['manifestSha256'] != self.manifest_hash or not isinstance(value['reviews'], list):
            raise ValueError('Existing reviews belong to another queue or are malformed')
        seen = set()
        for item in value['reviews']:
            key = item['recordId']
            if key in seen or key not in self.rows or item['decision'] not in DECISIONS:
                raise ValueError('Existing review contains an invalid or duplicate ID/decision')
            seen.add(key)
        return raw, value

    def state(self):
        raw, value = self.read()
        return {**value, 'version': hashlib.sha256(raw).hexdigest()}

    def validate(self, item):
        if not isinstance(item, dict) or item.get('recordId') not in self.rows or item.get('decision') not in DECISIONS:
            raise ValueError('Unknown record or decision')
        for k, limit in [('reviewer', 255), ('evidence', 2000), ('rightsEvidence', 2000), ('scriptKey', 255), ('contextEvidence', 2000)]:
            value = item.get(k, '')
            if not isinstance(value, str) or len(value) > limit or (k in ('reviewer', 'evidence') and not value.strip()):
                raise ValueError(f'Invalid {k}')
        if type(item.get('localResearchAllowed')) is not bool:
            raise ValueError('Invalid local permission status')
        if item['localResearchAllowed'] and not item.get('rightsEvidence','').strip():
            raise ValueError('Confirmed local permission requires evidence')
        context = item.get('context', {})
        if not isinstance(context, dict) or any(k not in ('style', 'material', 'region', 'period', 'site') or not isinstance(v, str) or not v.strip() or len(v)>1000 for k,v in context.items()) or (context and not item.get('contextEvidence','').strip()):
            raise ValueError('Context requires permitted fields and a source reference')
        row = self.rows[item['recordId']]
        g = item.get('geometry', {})
        if not isinstance(g, dict) or any(type(g.get(k)) is not int for k in ('x','y','width','height')):
            raise ValueError('Invalid geometry')
        if min(g['x'],g['y'])<0 or min(g['width'],g['height'])<1 or g['x']+g['width']>row['width'] or g['y']+g['height']>row['height']:
            raise ValueError('Geometry must remain inside source image')
        if item['decision'] == 'SINGLE_SIGN':
            importer.validated(self.pack, {'manifestSha256': self.manifest_hash, 'reviews': [item]}, require_permission=False)

    def save(self, request):
        raw, value = self.read()
        if request.get('manifestSha256') != self.manifest_hash or request.get('version') != hashlib.sha256(raw).hexdigest():
            raise Conflict('Reviews changed in another tab. Reload before saving; your current draft has not been written.')
        item = request['review']
        self.validate(item)
        reviews = {r['recordId']: r for r in value['reviews']}
        reviews[item['recordId']] = item
        new = encode({'manifestSha256': self.manifest_hash, 'reviews': list(reviews.values())})
        if self.path.exists():
            atomic_write(self.backup, raw)
        atomic_write(self.path, new)
        return {'version': hashlib.sha256(new).hexdigest(), 'count': len(reviews)}


class Conflict(ValueError):
    pass


def handler_for(store):
    template = Path(__file__).with_name('pg_review_workspace.html').read_text(encoding='utf-8')
    allowed = {row['review_image'] for row in store.rows.values()}
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, mime='application/json; charset=utf-8'):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "frame-ancestors 'self' http://127.0.0.1:3000 http://localhost:3000")
            self.end_headers()
            self.wfile.write(body)

        def error(self, status, message):
            self.send(status, encode({'error': message}))

        def valid_host(self):
            return self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'

        def do_GET(self):
            if not self.valid_host():
                return self.error(403, 'Local host required')
            path = urlsplit(self.path).path
            try:
                if path == '/':
                    return self.send(200, template.encode(), 'text/html; charset=utf-8')
                if path == '/api/state':
                    return self.send(200, encode({**store.state(), 'rows': list(store.rows.values())}))
                if path == '/reviews.json':
                    return self.send(200, store.read()[0])
                if path.lstrip('/') in allowed:
                    return self.send(200, importer.ex.checked_path(store.pack, path.lstrip('/')).read_bytes(), 'image/png')
                self.error(404, 'Not found')
            except (OSError, ValueError, KeyError) as exc:
                self.error(500, str(exc))

        def do_POST(self):
            if not self.valid_host() or self.headers.get('Origin') != f'http://127.0.0.1:{self.server.server_port}':
                return self.error(403, 'Same-origin local review page required')
            if self.path != '/api/review':
                return self.error(404, 'Not found')
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_REQUEST or self.headers.get_content_type() != 'application/json':
                    return self.error(400, 'Invalid request size or type')
                result = store.save(json.loads(self.rfile.read(size)))
                self.send(200, encode(result))
            except Conflict as exc:
                self.error(409, str(exc))
            except (ValueError, KeyError, TypeError) as exc:
                self.error(400, str(exc))
            except OSError as exc:
                self.error(500, f'Disk save failed: {exc}')
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack', required=True, type=Path)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    store = ReviewStore(args.pack)
    try:
        with HTTPServer(('127.0.0.1', args.port), handler_for(store)) as server:
            print(f'Review at http://127.0.0.1:{server.server_port}/', flush=True)
            print(f'Saving to {store.path}; {len(store.state()["reviews"])} existing reviews', flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print('\nReview workspace stopped. Saved decisions remain on disk.')
    finally:
        store.close()


if __name__ == '__main__':
    main()
