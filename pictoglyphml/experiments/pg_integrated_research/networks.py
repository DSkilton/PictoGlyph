"""Group-paired comparisons of sign usage by locality, date and name attestation."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from math import asin, cos, log, radians, sin, sqrt
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from ..pg_contextual_research import isicily
from .design import fingerprint


def _profile(tokens):
    counts = Counter(tokens)
    scale = sqrt(sum(n * n for n in counts.values()))
    return {k: n / scale for k, n in counts.items()}


def _similarity(a, b):
    return sum(v * b.get(k, 0) for k, v in a.items())


def _location(root):
    nodes = root.findall('.//origin/origPlace/geo')
    if len(nodes) != 1 or nodes[0].get('cert') == 'low':
        return None
    try:
        lat, lon = map(float, (nodes[0].text or '').split(','))
    except ValueError:
        return None
    if -90 <= lat <= 90 and -180 <= lon <= 180:
        return lat, lon


def _evidence(data):
    root = ET.fromstring(data)
    for n in root.iter():
        n.tag = n.tag.rsplit('}', 1)[-1]
    edition = root.find('.//div[@type="edition"][@subtype="primary"]')
    names = set()

    def visit(node):
        if node.get('cert') == 'low' or node.tag in isicily.BREAK | isicily.SKIP | {'choice'}:
            return
        if node.tag == 'persName':
            for name in node.findall('name'):
                if any(c.get('cert') == 'low' or c.tag not in {'name', 'w', 'hi'} for c in name.iter()):
                    continue
                parts = isicily._runs(name, 'GREEK')
                if len(parts) == 1 and len(parts[0]) >= 3:
                    names.add(parts[0])
        for child in node:
            visit(child)

    visit(edition)
    for node in edition.iter('persName'):
        node.tag = 'gap'
    return _location(root), names, ''.join(isicily._runs(edition, 'GREEK'))


def _extract(path, ids):
    with ZipFile(path) as archive:
        names = {Path(path).stem: path for path in isicily._verified(archive)}
        return {k: _evidence(archive.read(names[k])) for k in ids}


def _places(rows, snapshot):
    ids = tuple(sorted({identifier for row in rows for identifier in row['ids']}))
    values = _extract(snapshot, ids)
    metadata = {}
    for row in rows:
        if not row['region'] or row['region'].casefold() in {'sicily', 'sicilia', 'malta'}:
            continue
        sites, names, stripped = zip(*(values[k] for k in row['ids']))
        if None not in sites and len(set(sites)) == 1:
            metadata[row['group']] = sites[0], set().union(*names), _profile(''.join(stripped))
    return metadata


def _distance(a, b):
    p, q = map(radians, a)
    u, v = map(radians, b)
    delta = sin((p-u)/2)**2 + cos(p)*cos(u)*sin((q-v)/2)**2
    return 12742 * asin(sqrt(min(1., delta)))


def _result(queries, scores, note, **details):
    n = len(queries)
    supported = len(scores)
    shared = dict(metric='cosine_gain', n=n, supported=supported,
                  unsupported=n-supported, note=note,
                  validation_keys_sha256=fingerprint(sorted(q['group'] for q in queries)),
                  gains={k: x-y for k, (x, y) in scores.items()}, **details)
    if supported < 2:
        return dict(shared, status='BLOCKED_DATA', value=None, baseline=None,
                    reason='Fewer than two validation groups with both reference sets.')
    a, b = zip(*scores.values())
    return dict(shared, status='COMPLETE', value=sum(x-y for x, y in scores.values()) / n, baseline=0.,
                supported_mean=fmean(a), supported_control_mean=fmean(b),
                unsupported_rule='No contrast contributes zero gain over control.')


def _temporal(train, val, profiles):
    def dated(r):
        return r.get('date_basis') and r.get('date_min') is not None and r.get('date_max') is not None
    known = [r for r in train if dated(r)]
    queries = [r for r in val if dated(r)]
    scores = {}
    for q in queries:
        end = q['date_min']
        cut = end - 150
        past = [r for r in known if r['date_basis'] == q['date_basis'] and r['date_max'] < end]
        recent = [r for r in past if r['date_min'] >= cut]
        older = [r for r in past if r['date_max'] < cut]
        if recent and older:
            scores[q['group']] = tuple(fmean(_similarity(profiles[q['group']], profiles[r['group']]) for r in side)
                                       for side in (recent, older))
    return _result(queries, scores,
                   'Training intervals wholly within the 150 years before the earliest validation date vs wholly earlier. '
                   'Usage only. Dating evidence, genres and localities can confound this comparison.',
                   date_basis=sorted({r['date_basis'] for r in queries}))


def _neighbours(train, val, profiles, locations):
    geographic = locations is not None
    def eligible(row):
        return row['group'] in locations if geographic else bool(row.get('region_basis') and row['region'])
    by_place = defaultdict(list)
    for r in train:
        if eligible(r):
            by_place[r['region']].append(r['group'])
    queries = [q for q in val if eligible(q)]
    scores = {}
    network = {}
    links = defaultdict(set)
    stripped = {}
    edges = []
    if geographic:
        names = defaultdict(dict)
        for place, groups in by_place.items():
            for g in groups:
                for name in locations[g][1]:
                    names[name].setdefault(place, g)
        for name, places in names.items():
            for pair in combinations(sorted(places), 2):
                links[pair].add(name)
        for (a, b), forms in sorted(links.items()):
            example = names[min(forms)]
            edges.append(dict(a=a, b=b, forms=len(forms), example_groups=[example[a], example[b]]))
        stripped = {k: e[2] for k, e in locations.items() if e[2]}
    for q in queries:
        g, place = q['group'], q['region']
        others = sorted(p for p in by_place if p != place)
        if not others:
            continue
        def cosines(reference, others):
            return {p: fmean(_similarity(reference[g], reference[k]) for k in by_place[p] if k in reference)
                    for p in others if any(k in reference for k in by_place[p])}

        if not geographic:
            if place in by_place:
                similarities = cosines(profiles, [place, *others])
                scores[g] = similarities[place], fmean(similarities[p] for p in others)
            continue
        km = {p: fmean(_distance(locations[g][0], locations[k][0]) for k in by_place[p]) for p in others}
        others = [p for p in others if km[p] > 0]
        if len(others) > 1:
            similarities = cosines(profiles, others)
            nearest = min(others, key=km.get)
            scores[g] = similarities[nearest], fmean(similarities.values())
        if g not in stripped:
            continue
        residual = cosines(stripped, others)
        connected = [p for p in residual if tuple(sorted((p, place))) in links]
        unrelated = [p for p in residual if p not in connected]
        if connected and unrelated:
            def cost(p, c):
                return abs(log(km[c]/km[p])) + abs(log(len(by_place[c])/len(by_place[p])))
            controls = [min(unrelated, key=lambda c: cost(p, c)) for p in connected]
            network[g] = fmean(residual[p] for p in connected), fmean(residual[c] for c in controls)

    spatial = _result(queries, scores, ('Nearest other training locality vs equal weight over all other localities. '
                      'Catalogue origin coordinates, great-circle distance.' if geographic else
                      'Same region vs equal weight over other regions. No metric distances available.'),
                      training_localities=len(by_place))
    eligible_network = [q for q in queries if q['group'] in stripped]
    contact = _result(eligible_network, network, ('Training sites sharing a personal-name spelling vs unlinked sites '
                      'matched approximately on distance and sample size. Scored profiles omit tagged personal names. '
                      'Links may span periods. This proxy cannot identify people, trade, migration or transmission.' if geographic else
                      'No independent attested contact or name links in this release.'),
                      edges=edges, trade_or_migration='BLOCKED_DATA')
    return spatial, contact


def run(train, val, seed, snapshot):
    rows = train + val
    if len({r['group'] for r in rows}) != len(rows) or any(
            r['split'] != side for side, cohort in (('train', train), ('validation', val)) for r in cohort):
        raise ValueError('Expected disjoint training and validation groups')
    locations = _places(rows, snapshot) if snapshot else None
    profiles = {r['group']: _profile(r['tokens']) for r in rows}
    spatial, contact = _neighbours(train, val, profiles, locations)
    return dict(P12=spatial, P13=_temporal(train, val, profiles), P14=contact)
