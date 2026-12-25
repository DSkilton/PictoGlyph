"""P14 secondary contrast using modelled coastal links around 200 CE."""
from collections import defaultdict
from hashlib import sha256
from math import log
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import csv
import json

from ..pg_contextual_research import isicily
from .networks import _distance, _location, _profile, _result, _similarity


REVISION = '65881112a6e5246d0bf3a90ac22dad7a2728cc2d'
SOURCE = f'https://github.com/emeeks/orbis_v2/tree/{REVISION}'
FILES = {'LICENSE': '36ebaece1eded4daf43020769cef53c55e09bfd5a3469055e3b317d4b024c0aa',
         'sites_extended.csv': '3f80440d118dd391bc68673ec352a2d029da42a4dcfc04720442130f4c8d3817',
         'routes_topo_o2.json': '3f5de0de4d1b453b5e6fee503000de6276e23670d08d329adb7b375e17b218a6'}
SITES = {'Siracusa': ('462503', 50455), 'Messina': ('462538', 50516), 'Marsala': ('462281', 50505),
         'Palermo': ('462410', 50714), 'Agrigento': ('462086', 50715)}


def _verify(name, data):
    if sha256(data).hexdigest() != FILES[name]:
        raise ValueError(f'ORBIS checksum mismatch for {name}')
    return data.decode('utf-8')


def prefetch(cache, offline):
    folder = cache / f'orbis-{REVISION}'
    for name in FILES:
        path = folder / name
        if path.exists() or offline:
            _verify(name, path.read_bytes())
            continue
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as tmp:
            with urlopen(f'https://raw.githubusercontent.com/emeeks/orbis_v2/{REVISION}/{name}', timeout=60) as response:
                data = response.read(1_000_000)
            _verify(name, data)
            part = Path(tmp) / name
            part.write_bytes(data)
            part.replace(path)
    return folder


def _routes(folder):
    files = {k: _verify(k, (folder / k).read_bytes()) for k in FILES}
    sites = {int(r['id']): (float(r['y']), float(r['x'])) for r in csv.DictReader(files['sites_extended.csv'].splitlines())
             if r['province'] == 'Sicilia' and r['modern'] == 'Italy'}
    routes = json.loads(files['routes_topo_o2.json'])['objects']['new_routes']['geometries']
    edges = set()
    for r in routes:
        p = r['properties']
        pair = frozenset((p['sid']-200000, p['tid']-200000))
        if p['t'] == 'coastal' and len(pair) == 2 and pair <= sites.keys():
            edges.add(pair)
    return sites, edges


def _site(row, sites, archive):
    if row['region'] not in SITES or row.get('date_basis') != 'origDate' or row['date_min'] is None:
        return None
    if not 100 <= row['date_min'] <= row['date_max'] <= 300:
        return None
    pleiades, site = SITES[row['region']]
    for identity in row['ids']:
        root = ET.fromstring(archive.read(f'ISicily-{isicily.REVISION}/inscriptions/{identity}.xml'))
        for el in root.iter():
            el.tag = el.tag.rsplit('}', 1)[-1]
        points = root.findall('.//origin/origPlace/placeName[@type="ancient"]')
        if len(points) != 1 or points[0].get('cert') == 'low':
            return None
        if points[0].get('ref', '').replace('http://', 'https://') != 'https://pleiades.stoa.org/places/' + pleiades:
            return None
        coords = _location(root)
        if coords is None or _distance(coords, sites[site]) > 5:
            return None
    return site


def _contrast(q, train, mapping, sites, edges):
    place = mapping[q['group']]
    reference = defaultdict(list)
    query = _profile(q['tokens'])
    for r in train:
        other = mapping[r['group']]
        if other and other != place and r['date_max'] >= q['date_min'] and r['date_min'] <= q['date_max']:
            reference[other].append(_similarity(query, _profile(r['tokens'])))
    linked = [p for p in reference if frozenset((place, p)) in edges]
    unlinked = sorted(set(reference)-set(linked))
    km = {p: _distance(sites[p], sites[place]) for p in reference}
    comparisons = []
    for p in sorted(linked):
        matches = [c for c in unlinked if 2/3 <= km[p]/km[c] <= 1.5]
        if matches:
            c = min(matches, key=lambda m: abs(log(km[p]/km[m])))
            comparisons.append(dict(query_site=place, linked=p, control=c, km_linked=km[p], km_control=km[c],
                                    linked_mean=fmean(reference[p]), control_mean=fmean(reference[c])))
    return comparisons


def run(train, val, seed, snapshot, path):
    if len({r['group'] for r in train + val}) != len(train + val) or any(
            r['split'] != side for side, cohort in (('train', train), ('validation', val)) for r in cohort):
        raise ValueError('Expected disjoint training and validation groups')
    sites, edges = _routes(path)
    with ZipFile(snapshot) as archive:
        isicily._verified(archive)
        mapping = {r['group']: _site(r, sites, archive) for r in train + val}
    queries = [r for r in val if mapping[r['group']]]
    pairs = {q['group']: _contrast(q, train, mapping, sites, edges) for q in queries}
    scores = {g: (fmean(r['linked_mean'] for r in rows), fmean(r['control_mean'] for r in rows))
              for g, rows in pairs.items() if rows}
    return _result(queries, scores, 'Small ORBIS coastal route pilot. Five city crosswalk, dates wholly 100–300 CE '
                   'with overlap. Direct coastal link vs no direct link at similar distance (factor ≤1.5). '
                   'Modelled connections only. No inference of trade or migration.',
                   pairs=pairs, crosswalk=SITES, source=SOURCE, digests=FILES, credit='ORBIS v2, Elijah Meeks (2013), MIT',
                   training_mapped=sum(bool(mapping[r['group']]) for r in train), coastal_edges=len(edges))
