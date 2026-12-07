"""Save a local research snapshot of SigLA's public data without executing JavaScript."""
import argparse
import hashlib
import json
import re
from html.parser import HTMLParser
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, HTTPRedirectHandler, build_opener
from urllib.parse import urlsplit

ROOT = Path('/mnt/i/PictoGlyph/data/research-datasets/ancient-batch3/sigla')
BASE = 'https://sigla.phis.me/'
FILES = ('database.js', 'sign-list.html', 'browse.html', 'about.html')
LIMIT = 256 * 1024 * 1024


class SameOriginRedirect(HTTPRedirectHandler):
    """Keep downloads on the original HTTPS publisher host."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != 'https' or target.netloc != 'sigla.phis.me':
            raise ValueError('Unexpected redirect: ' + newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(name, directory, opener):
    """Download a bounded file and record its locally computed SHA-256."""
    url = BASE + name
    request = Request(url, headers={'User-Agent': 'PictoGlyph academic research snapshot', 'Accept-Encoding': 'identity'})
    digest = hashlib.sha256()
    count = 0
    with opener.open(request, timeout=60) as response, (directory / name).open('xb') as stream:
        if response.geturl() != url:
            raise ValueError('Unexpected final URL: ' + response.geturl())
        mime = response.headers.get('Content-Type', '')
        expected = response.headers.get('Content-Length')
        if expected is not None and int(expected) > LIMIT:
            raise ValueError('File too large: ' + name)
        first = True
        for block in iter(lambda: response.read(1024 * 1024), b''):
            if first and name.endswith('.js') and ('html' in mime.lower() or block.lstrip().lower().startswith((b'<!doctype html', b'<html'))):
                raise ValueError('Expected JavaScript data, received HTML')
            first = False
            count += len(block)
            if count > LIMIT:
                raise ValueError('File too large: ' + name)
            digest.update(block)
            stream.write(block)
        if not count or (expected is not None and count != int(expected)):
            raise ValueError('Empty or incomplete response: ' + name)
    return {'file': name, 'url': url, 'bytes': count, 'sha256': digest.hexdigest(), 'content_type': mime, 'retrieved_at_utc': datetime.now(timezone.utc).isoformat()}


class LicenceParser(HTMLParser):
    """Read licence links and visible text without executing HTML or JavaScript."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []
        self.text = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'):
            self.hidden += 1
        if tag == 'a' and not self.hidden:
            self.links.append(dict(attrs).get('href') or '')

    def handle_endtag(self, tag):
        if tag in ('script', 'style') and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden:
            self.text.append(data)


def licence_evidence(html):
    """Recognise the publisher's stated licence even when the text spans HTML tags."""
    parser = LicenceParser()
    parser.feed(html)
    text = ' '.join(' '.join(parser.text).split())
    links = [url for url in parser.links if re.fullmatch(r'https?://creativecommons\.org/licenses/by-nc-sa/4\.0/?', url, re.I)]
    if links and re.search(r'dataset\s+and\s+drawings\s+are\s+available\s+under', text, re.I):
        return {'licence_url': links[0], 'evidence': 'Publisher states that the dataset and drawings are available under the linked licence.'}
    return None


def acquire(root, opener=None):
    """Keep failed attempts for inspection and publish only fully verified snapshots."""
    root = Path(root).expanduser().absolute()
    if any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError('Symlinked destination is not allowed')
    root.mkdir(parents=True, exist_ok=True)
    opener = opener or build_opener(SameOriginRedirect())
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    staging = root / ('.incomplete-' + stamp)
    staging.mkdir()
    records = []
    try:
        for name in FILES:
            record = download(name, staging, opener)
            records.append(record)
            print(f"VERIFIED LOCAL {name} {record['bytes']:,} bytes {record['sha256']}", flush=True)
        evidence = licence_evidence((staging / 'about.html').read_text(encoding='utf-8', errors='replace'))
        if not evidence:
            raise ValueError('Expected licence statement and link not found; inspect source manually')
        manifest = {'source': BASE, 'creators': ['Ester Salgarella', 'Simon Castellan'], 'licence': 'CC BY-NC-SA 4.0', **evidence, 'representation': 'raw web data and HTML; not extracted sign images', 'language': 'undeciphered', 'script': 'Linear A', 'publisher_checksum_verified': False, 'trainingDataApproved': False, 'databaseImportApproved': False, 'files': records}
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        output = root / stamp
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
        return output
    except Exception as exc:
        (staging / 'failure.json').write_text(json.dumps({'error': str(exc), 'files': records, 'trainingDataApproved': False, 'databaseImportApproved': False}, indent=2) + '\n', encoding='utf-8')
        print('Incomplete files retained for inspection:', staging, flush=True)
        raise


def main():
    """Preview or acquire the four known public resources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--accept-noncommercial', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print('\n'.join(BASE + name for name in FILES))
        print('Destination:', args.output)
        print('Licence: CC BY-NC-SA 4.0. No training approval.')
        return
    if not args.accept_noncommercial:
        parser.error('--accept-noncommercial is required')
    print('Snapshot:', acquire(args.output))


if __name__ == '__main__':
    main()
