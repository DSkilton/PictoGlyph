"""Pinned I.Sicily EpiDoc editions. No photographs, translations or publisher test data."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET
import re
import shutil
import tempfile
import unicodedata
import zipfile

REVISION = 'baab6679196e9281716de86af73a26c43d681041'
URL = f'https://codeload.github.com/ISicily/ISicily/zip/{REVISION}'
DIGEST = '69c43e7e364bf57dab3770c7a707f1c44b492a49913dbd22378671b6f131c77c'
LICENSE = 'https://creativecommons.org/licenses/by/4.0/'
LANG = '{http://www.w3.org/XML/1998/namespace}lang'
LANGUAGES = {'grc', 'scx-Grek', 'xly-Grek'}
BREAK = {'gap', 'unclear', 'supplied', 'del', 'surplus', 'space', 'g', 'num', 'foreign',
         'note', 'desc', 'placeName', 'date', 'lb', 'cb', 'milestone', 'damage', 'am', 'handShift'}
SKIP = {'ex', 'reg', 'corr', 'expansion'}


def _verified(archive):
    files = sorted(p for p in archive.namelist() if re.fullmatch(
        rf'ISicily-{REVISION}/inscriptions/ISic[0-9]+\.xml', p))
    if len(files) != 5136 or any(archive.getinfo(p).file_size > 250000 for p in files):
        raise ValueError('Unexpected I.Sicily snapshot contents')
    digest = sha256()
    for name in files:
        digest.update(Path(name).name.encode() + b'\0' + sha256(archive.read(name)).digest())
    if digest.hexdigest() != DIGEST:
        raise ValueError('I.Sicily XML snapshot digest mismatch')
    return files


def fetch(path: Path):
    if path.exists():
        with zipfile.ZipFile(path) as archive:
            _verified(archive)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        incoming = Path(tmp) / 'snapshot.zip'
        with urlopen(URL, timeout=120) as response, incoming.open('wb') as out:
            shutil.copyfileobj(response, out, 1024 * 1024)
        with zipfile.ZipFile(incoming) as archive:
            _verified(archive)
        incoming.replace(path)


def _characters(element):
    if element.tag in BREAK or element.get('cert') == 'low':
        return '|'
    if element.tag in SKIP:
        return ''
    if element.tag == 'choice':
        preferred = [e for e in element if e.tag in ('sic', 'orig', 'abbr')]
        return _characters(preferred[0]) if len(preferred) == 1 else '|'
    body = (element.text or '') + ''.join(_characters(child) + (child.tail or '') for child in element)
    if element.tag in ('ab', 'div', 'l', 'lg', 'w'):
        return '|' + body + '|'
    return body


def _runs(element, script):
    value = unicodedata.normalize('NFD', _characters(element).lower()).replace('ς', 'σ')
    chars = []
    for c in value:
        if unicodedata.category(c).startswith('M'):
            continue
        chars.append(c if c.isalpha() and unicodedata.name(c, '').startswith(script) else '|')
    return [seq for seq in ''.join(chars).split('|') if seq]


def _expansions(edition):
    def visit(el):
        if el.tag in BREAK | SKIP | {'choice'} or el.get('cert') == 'low':
            return
        if el.tag == 'expan':
            yield el
        else:
            for child in el:
                yield from visit(child)

    for node in visit(edition):
        if any(child.get('cert') == 'low' for child in node):
            continue
        if [child.tag for child in node] != ['abbr', 'ex'] or node.get('cert') == 'low':
            continue
        if len(node[0]) or len(node[1]) or any((s or '').strip() for s in (node.text, node[0].tail, node[1].tail)):
            continue
        abbr, suffix = _runs(node[0], 'GREEK'), _runs_text(node[1].text)
        if len(abbr) == len(suffix) == 1:
            yield (abbr[0], abbr[0] + suffix[0])


def _runs_text(text):
    span = ET.Element('span')
    span.text = text
    return _runs(span, 'GREEK')


def _dates(root):
    dates = root.findall('.//origin/origDate')
    if len(dates) == 1 and dates[0].get('cert') != 'low' and dates[0].get('datingMethod') == '#julian':
        start, end = (dates[0].get(key, '') for key in ('notBefore-custom', 'notAfter-custom'))
        if all(re.fullmatch(r'-?[0-9]{1,4}', x) for x in (start, end)) and int(start) <= int(end):
            return int(start), int(end)
    return None, None


def _place(root):
    nodes = root.findall('.//origin/origPlace')
    if len(nodes) == 1 and nodes[0].get('cert') != 'low':
        places = nodes[0].findall('placeName[@type="modern"]')
        if len(places) == 1 and places[0].get('cert') != 'low' and places[0].get('ref'):
            return (places[0].text or '').strip()
    return ''


def _aliases(root):
    for element in root.findall('.//publicationStmt/idno'):
        if element.get('type') in {'EDH', 'EDR', 'PHI', 'TM', 'EDCS'} and (element.text or '').strip():
            yield (element.get('type'), element.text.strip())
    for node in root.findall('.//msIdentifier'):
        repository = node.find('repository')
        if repository is None or not repository.get('ref'):
            continue
        for identity in node.findall('idno[@type="inventory"]'):
            inv = re.sub(r'\s+', '', (identity.text or '').casefold())
            if any(ch.isdigit() for ch in inv):
                yield ('inventory', repository.get('ref'), inv)


def parse(data, identity):
    root = ET.fromstring(data)
    for node in root.iter():
        node.tag = node.tag.rsplit('}', 1)[-1]
    licenses = [n.get('target', '').replace('http://', 'https://') for n in root.findall('.//licence')]
    if licenses != [LICENSE]:
        return 'other_licence'
    primary = root.findall('.//div[@type="edition"][@subtype="primary"]')
    if len(primary) != 1 or primary[0].get(LANG) not in LANGUAGES:
        return 'outside_selected_editions'
    edition = primary[0]
    lang = edition.get(LANG).split('-')[0]
    if any(e.get(LANG, edition.get(LANG)) != edition.get(LANG) for e in edition.iter()):
        return 'mixed_language'
    sequences = _runs(edition, 'GREEK')
    letters = ''.join(sequences)
    if len(letters) < 2:
        return 'insufficient_visible_letters'
    parallels = []
    trans = root.findall('.//div[@type="edition"][@subtype="transliteration"]')
    if lang in ('scx', 'xly') and len(trans) == 1 and trans[0].get(LANG) == lang + '-Latn':
        roman = _runs(trans[0], 'LATIN')
        if [len(x) for x in sequences] == [len(x) for x in roman]:
            parallels.append((letters, ''.join(roman), identity))
    low, high = _dates(root)
    return dict(id=identity, aliases=list(_aliases(root)), letters=letters, sequences=sequences, language=lang,
                date_evidence=[d.get('evidence', '') for d in root.findall('.//origin/origDate')],
                date_min=low, date_max=high, region=_place(root), paired=parallels,
                material=(root.findtext('.//support/material') or '').strip(),
                editors=[(''.join(x.itertext())).strip() for x in root.findall('.//titleStmt/editor')],
                expansions=[(a, b, identity) for a, b in _expansions(edition)] if lang == 'grc' else [])


def _components(items):
    parents = {item['id']: item['id'] for item in items}
    seen = {}

    def root(key):
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for item in items:
        key = item['id']
        letters = item['letters']
        signatures = [*item['aliases'], ('text', letters)]
        if 10 <= len(letters) <= 512:
            signatures.extend(('text', letters[:i] + letters[i+1:]) for i in range(len(letters)))
        for sig in signatures:
            other = seen.setdefault(sig, key)
            a, b = root(key), root(other)
            parents[max(a, b)] = min(a, b)
    grouped = defaultdict(list)
    for item in items:
        grouped[root(item['id'])].append(item)
    return grouped


def _aggregate(group, items):
    def common(key, missing=''):
        values = {item[key] for item in items}
        return values.pop() if len(values) == 1 else missing

    dates = {(m['date_min'], m['date_max']) for m in items}
    start, end = dates.pop() if len(dates) == 1 else (None, None)
    split = 'validation' if int(sha256(('isicily-v1:' + group).encode()).hexdigest(), 16) % 5 == 0 else 'train'
    sequences = [list(seq) for item in items for seq in item['sequences']]
    return dict(group=group, split=split, source='https://doi.org/10.5281/zenodo.2556743', script='Greek',
                language=common('language'), date_min=start, date_max=end, date_basis='origDate' if start is not None else '',
                region=common('region'), region_basis='origPlace_modern_locality', material=common('material'), ordered=True, sequences=sequences,
                tokens=[c for seq in sequences for c in seq], ids=[i['id'] for i in items],
                editors=sorted({editor for item in items for editor in item['editors']}),
                dating_evidence={item['id']: item['date_evidence'] for item in items if any(item['date_evidence'])},
                sequence_ids=[item['id'] for item in items for seq in item['sequences']],
                paired=[p for item in items for p in item['paired']],
                expansions=[p for item in items for p in item['expansions']])


def load(path: Path):
    counts = Counter()
    items = []
    with zipfile.ZipFile(path) as archive:
        for name in _verified(archive):
            record = parse(archive.read(name), Path(name).stem)
            if isinstance(record, str):
                counts[record] += 1
            else:
                items.append(record)
    corpora = {'sicily-greek': [], 'sicily-paired': []}
    for group, records in _components(items).items():
        if len({x['language'] for x in records}) > 1:
            counts['mixed_component'] += len(records)
            continue
        row = _aggregate(group, records)
        if row['language'] == 'grc':
            corpora['sicily-greek'].append(row)
        elif row['paired']:
            corpora['sicily-paired'].append(row)
        else:
            counts['no_equal_length_alignment'] += len(records)
    return corpora, dict(snapshot=REVISION, xml_sha256=DIGEST, records=5136, excluded=dict(counts),
                         licence=LICENSE, source=URL, credit='I.Sicily, University of Oxford and individual edition editors')
