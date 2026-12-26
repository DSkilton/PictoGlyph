from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen

BASE = 'https://codh.rois.ac.jp/pmjt/book/'
FIELDS = ('group', 'partition', 'material', 'representation', 'region', 'period', 'date_start', 'date_end', 'reviewer', 'evidence')
ERA_STARTS = {'慶長':1596,'元和':1615,'寛永':1624,'正保':1644,'慶安':1648,'承応':1652,'明暦':1655,'万治':1658,'寛文':1661,'延宝':1673,'天和':1681,'貞享':1684,'元禄':1688,'宝永':1704,'正徳':1711,'享保':1716,'元文':1736,'寛保':1741,'延享':1744,'寛延':1748,'宝暦':1751,'明和':1764,'安永':1772,'天明':1781,'寛政':1789,'享和':1801,'文化':1804,'文政':1818,'天保':1830,'弘化':1844,'嘉永':1848,'安政':1854,'万延':1860,'文久':1861,'元治':1864,'慶応':1865,'明治':1868}
MAX_BYTES = 2_000_000


class CatalogueTable(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.rows = []

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.stack.append({'cells': [], 'cell': None})
        elif tag in ('td', 'th') and self.stack:
            self.stack[-1]['cell'] = []
        elif tag in ('br', 'p', 'div'):
            self.handle_data(' ')

    def handle_data(self, data):
        for row in self.stack:
            if row['cell'] is not None:
                row['cell'].append(data)

    def handle_endtag(self, tag):
        if not self.stack:
            return
        row = self.stack[-1]
        if tag in ('td', 'th') and row['cell'] is not None:
            row['cells'].append(' '.join(''.join(row['cell']).split()))
            row['cell'] = None
            for parent in self.stack[:-1]:
                if parent['cell'] is not None:
                    parent['cell'].append(' ')
        elif tag == 'tr':
            self.rows.append(self.stack.pop()['cells'])

    def metadata(self, identifier):
        values = {}
        for row in self.rows:
            if len(row) == 2 and row[0]:
                if row[0] in values and values[row[0]] != row[1]:
                    raise ValueError(f'Conflicting catalogue field: {row[0]}')
                values[row[0]] = row[1]
        if values.get('国文研書誌ID') != identifier or not values.get('統一書名'):
            raise ValueError('Catalogue identifier or title not verified')
        return values


def publication_year(raw):
    raw = unicodedata.normalize('NFKC', raw)
    if not raw or any(x in raw for x in ('?', '頃', '推定', '不明', 'か', '||', '～', '〜', '以前', '以後')):
        return None
    pattern = '(' + '|'.join(ERA_STARTS) + r')\s*(元|[0-9]{1,2})\s*年?'
    matches = list(re.finditer(pattern, raw))
    if len(matches) != 1 or raw[matches[0].end():].strip():
        return None
    match = matches[0]
    era, number = match.groups()
    number = 1 if number == '元' else int(number)
    start = ERA_STARTS[era]
    next_start = next((v for v in ERA_STARTS.values() if v > start), 1912)
    year = start + number - 1
    return year if number >= 1 and year <= next_start else None


def propose(row, fields, url, sha):
    result = dict(row)
    publication = [v for k, v in fields.items() if k.startswith('出版表') and '刊年' in k]
    year = publication_year(publication[0]) if len(publication) == 1 else None
    kind = fields.get('刊写の別', '')
    proposed = {}
    if kind in {'刊', '写'}:
        proposed['representation'] = {'刊':'printed_text','写':'handwritten_text'}[kind]
    if year is not None and kind == '刊':
        proposed.update(date_start=str(year), date_end=str(year))
        if 1604 <= year <= 1867:
            proposed['period'] = 'Edo'
    for field, value in proposed.items():
        if not result[field]:
            result[field] = value
    evidence = f'CODH/NIJL {url}; SHA-256 {sha}; candidate only; 刊写の別={kind}; publication statement={publication}; dates denote catalogue edition publication year (era-year conversion), not original composition.'
    if proposed and not result['evidence']:
        result['evidence'] = evidence
    return result, proposed


def fetch(url):
    request = Request(url, headers={'User-Agent':'PictoGlyph academic catalogue metadata review/1.0'})
    with urlopen(request, timeout=30) as response:
        if not response.geturl().startswith(BASE):
            raise ValueError('Unexpected catalogue redirect')
        payload = response.read(MAX_BYTES + 1)
        if len(payload) > MAX_BYTES:
            raise ValueError('Catalogue page exceeds size limit')
        return payload


def run(template, output, fetcher=fetch, delay=1.0):
    with template.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError('Unexpected review template schema')
        rows = list(reader)
    if not rows or len({r['group'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate manuscript groups')
    for row in rows:
        if row['partition'] not in {'train','validation'} or not re.fullmatch(r'classical-hiragana:[0-9]+', row['group']):
            raise ValueError('Unexpected or held-out manuscript')
        if row['reviewer'].strip():
            raise ValueError('Use the original unreviewed template')
    output.mkdir(parents=True, exist_ok=False)
    raw_dir = output / 'sources'
    raw_dir.mkdir()
    results, records = [], []
    for index, row in enumerate(rows, 1):
        identifier = row['group'].split(':')[1]
        url = BASE + identifier + '/'
        record = {'group':row['group'], 'partition':row['partition'], 'url':url, 'retrieved_at':datetime.now(timezone.utc).isoformat()}
        result = dict(row)
        try:
            payload = fetcher(url)
            (raw_dir / f'{identifier}.html').write_bytes(payload)
            sha = hashlib.sha256(payload).hexdigest()
            record['sha256'] = sha
            parser = CatalogueTable()
            parser.feed(payload.decode('utf-8-sig'))
            fields = parser.metadata(identifier)
            result, proposed = propose(row, fields, url, sha)
            record.update(status='REVIEW_REQUIRED', catalogue=fields, proposed=proposed)
        except (OSError, ValueError, UnicodeError) as exc:
            record.update(status='UNRESOLVED', error=str(exc))
        results.append(result)
        records.append(record)
        print(f'{index}/{len(rows)} {identifier}: {record["status"]} {record.get("proposed", {})}', flush=True)
        if index < len(rows):
            time.sleep(delay)
    with (output / 'manuscript-review-candidates.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)
    (output / 'catalogue-evidence.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = {'requested':len(rows), 'retrieved':sum(r['status']=='REVIEW_REQUIRED' for r in records), 'unresolved':sum(r['status']=='UNRESOLVED' for r in records), 'proposed_fields':{field:sum(bool(r.get('proposed',{}).get(field)) for r in records) for field in FIELDS[2:8]}, 'training_approved':False}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description='Retrieve source-backed development manuscript metadata candidates')
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.template, args.output)


if __name__ == '__main__':
    main()
