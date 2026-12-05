"""Serve an existing E05 v1.1 review packet on localhost without changing it."""
import argparse
import hashlib
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_OUTPUT = Path('/mnt/e/ml/experiments/pictoglyph/e05-meh-v1.1')
DEFAULT_ROOT = Path('/mnt/i/PictoGlyph/data/research-datasets')
DEFAULT_TEMPLATE = Path('/mnt/e/ml/projects/pictoglyph/pictoglyphml/experiments/e05_review.html')
MAX_BYTES = 128 * 1024**2


def read(path):
    with path.open('rb') as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f'File too large: {path}')
    return data


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare_view(output, root, template):
    summary = json.loads(read(output / 'summary.json'))
    raw = read(output / 'review_packet.json')
    staged = read(output / 'staged_annotations.jsonl')
    if sha(raw) != summary['packet_sha256'] or sha(staged) != summary['stage_sha256']:
        raise ValueError('Packet or staging checksum mismatch')
    packet = json.loads(raw)
    if packet['version'] != '1.1.0' or packet['stage_sha256'] != sha(staged) or packet['manifest_sha256'] != summary['manifest_sha256']:
        raise ValueError('Unexpected packet version or identity')
    template_text = template.read_text(encoding='utf-8')
    if sha(template_text.encode()) != summary['template_sha256'] or template_text.count('__PACKET__') != 1:
        raise ValueError('Template differs from the original E05 run. Use the original v1.1 template.')
    root = (root / 'scripts/egyptian-meh/extracted').resolve(strict=True)
    wanted = {item['annotation_id'] for item in packet['items']}
    records = {}
    for line in staged.splitlines():
        row = json.loads(line)
        key = row['annotation_id']
        if key in wanted:
            if key in records:
                raise ValueError('Duplicate annotation ID')
            records[key] = row
    if not wanted or len(wanted) != len(packet['items']) or wanted != records.keys():
        raise ValueError('Missing or duplicate packet annotation IDs')
    images = {}
    for item in packet['items']:
        row = records[item['annotation_id']]
        image = row['image']
        if item['box'] != row['box'] or item['line_box'] != row['line_box'] or (item['width'], item['height']) != (image['width'], image['height']):
            raise ValueError('Packet geometry differs from staged record')
        path = Path(image['path']).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'Image outside MEH root or missing: {path}')
        mime = mimetypes.guess_type(path.name)[0]
        if mime not in {'image/png', 'image/jpeg', 'image/webp', 'image/gif', 'image/bmp'}:
            raise ValueError(f'Unsupported browser image: {path}')
        route = '/image/' + item['annotation_id']
        images[route] = (path, image['sha256'], mime)
        item['image_uri'] = route
    packet['packet_sha256'] = sha(raw)
    html = template_text.replace('__PACKET__', json.dumps(packet, ensure_ascii=True).replace('<', '\\u003c'))
    html = html.replace('probe.src=r.image_uri;', "probe.src=r.image_uri;setTimeout(()=>{if(token===generation&&!loaded)$('status').textContent='Image not loaded. Check viewer terminal for errors; do not accept/reject.';},15000);")
    return html.encode(), images, root


def handler_for(html, images, root):
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, data, mime):
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get('Host') not in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}:
                self.send_error(403)
                return
            route = urlsplit(self.path).path
            if route == '/':
                self.send_bytes(html, 'text/html; charset=utf-8')
                return
            if route not in images:
                self.send_error(404)
                return
            path, expected, mime = images[route]
            try:
                if path.resolve(strict=True) != path or not path.is_relative_to(root):
                    raise ValueError('Image path changed')
                data = read(path)
                if sha(data) != expected:
                    raise ValueError('Image checksum changed')
            except (OSError, ValueError) as exc:
                print(f'Image blocked: {path}: {exc}', flush=True)
                self.send_error(409, 'Original unavailable or changed')
                return
            self.send_bytes(data, mime)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--template', type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    html, images, root = prepare_view(args.output, args.root, args.template)
    with HTTPServer(('127.0.0.1', args.port), handler_for(html, images, root)) as server:
        print(f'Open http://localhost:{server.server_port}/ in your Windows browser. {len(images)} review regions. Ctrl+C stops the viewer.', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
