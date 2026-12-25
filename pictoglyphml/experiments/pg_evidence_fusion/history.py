"""P24–P25. Test supplied contexts against sign profiles in separate inscription groups."""
from collections import defaultdict
from itertools import combinations
from math import log
from statistics import fmean
from zipfile import ZipFile

from ..pg_contextual_research import isicily
from ..pg_contextual_research.comparisons import write_records
from ..pg_integrated_research import networks, routes


def _catalogued(row, places):
    a, b = row.get('date_min'), row.get('date_max')
    if not row.get('date_basis') or a is None or b is None:
        return False
    if type(a) is not int or type(b) is not int or a > b:
        raise ValueError('Invalid inscription interval')
    return bool(row.get('region_basis') and row.get('region') and (places is None or row['group'] in places))


def _near(q, bank, locations):
    if locations is None:
        return q['region'] if q['region'] in bank else None
    point = locations[q['group']][0]
    distances = {site: fmean(networks._distance(point, locations[g][0]) for g in groups)
                 for site, groups in bank.items() if site != q['region']}
    return min((site for site in distances if distances[site] > 0),
               key=lambda p: (distances[p], p), default=None)


def _place_time(train, val, locations, output):
    profiles = {r['group']: networks._profile(r['tokens']) for r in train + val}
    comparisons, records = {}, []
    for q in val:
        g, end = q['group'], q['date_min']
        past, recent = defaultdict(list), defaultdict(list)
        for r in train:
            if r['date_max'] >= end or r['date_basis'] != q['date_basis'] or r['region_basis'] != q['region_basis']:
                continue
            if locations is not None and r['region'] == q['region']:
                continue
            past[r['region']].append(r['group'])
            if r['date_min'] >= end - 150:
                recent[r['region']].append(r['group'])
        if len(recent) < 2 or past == recent:
            continue
        near, near_recent = _near(q, past, locations), _near(q, recent, locations)
        if not near or not near_recent:
            continue

        def scores(bank):
            return {site: fmean(networks._similarity(profiles[g], profiles[k]) for k in groups)
                    for site, groups in bank.items()}

        all_past, dated = scores(past), scores(recent)
        joint, time_only = dated[near_recent], fmean(dated.values())
        comparisons[g] = joint, time_only
        records.append(dict(group=g, joint=joint, recent_only=time_only, local_past=all_past[near],
                            all_past=fmean(all_past.values()), recent_site=near_recent, past_site=near,
                            recent_groups=len(recent[near_recent]), recent_sites=len(recent)))
    write_records(output / 'place-time.jsonl', records)
    controls = {k: fmean(r[k] for r in records) for k in ('joint', 'recent_only', 'local_past', 'all_past')} if records else {}
    method = 'Nearest distinct locality' if locations is not None else 'Same catalogue region'
    return networks._result(val, comparisons, method + ' vs equal site weights in the preceding 150 years. '
                            'Training intervals must fit entirely before the query start. Supplied context, no origin inference.',
                            training_groups=len(train), supported_means=controls, window_years=150)


def _name_graph(train, places):
    names = defaultdict(list)
    for r in train:
        for name in sorted(places[r['group']][1]):
            names[name].append(r)
    graph = defaultdict(list)
    for rows in names.values():
        for a, b in combinations(rows, 2):
            edge = frozenset((a['region'], b['region']))
            start, end = max(a['date_min'], b['date_min']), min(a['date_max'], b['date_max'])
            if len(edge) == 2 and start <= end:
                graph[edge].append((start, end, a['group'], b['group']))
    return graph


def _pairs(q, references, places, links):
    by_site = defaultdict(list)
    for r in references:
        if r['region'] != q['region'] and places[r['group']][2]:
            by_site[r['region']].append(r['group'])
    point, _, profile = places[q['group']]
    distance = {site: fmean(networks._distance(point, places[g][0]) for g in groups) for site, groups in by_site.items()}

    def score(site):
        return fmean(networks._similarity(profile, places[g][2]) for g in by_site[site])

    pairs = []
    for p in sorted(by_site.keys() & links.keys()):
        controls = [c for c in by_site if c not in links and distance[c] > 0 and 2/3 <= distance[p]/distance[c] <= 1.5]
        if controls:
            def cost(c):
                return abs(log(distance[c]/distance[p])) + abs(log(len(by_site[c])/len(by_site[p]))), c
            other = min(controls, key=cost)
            pairs.append(dict(linked=p, control=other, km_linked=distance[p], km_control=distance[other],
                              n_linked=len(by_site[p]), n_control=len(by_site[other]), evidence=links[p],
                              linked_mean=score(p), control_mean=score(other)))
    return pairs


def _graph(train, val, places, snapshot, route_path, output):
    if snapshot is None:
        record = networks._result([], {}, 'No verified historical graph crosswalk for this release.')
        record['reason'] = record['note']
        return record
    sites, edges, mapping = {}, set(), {}
    if route_path is not None:
        sites, edges = routes._routes(route_path)
        with ZipFile(snapshot) as archive:
            isicily._verified(archive)
            mapping = {r['group']: routes._site(r, sites, archive) for r in train + val}
    names = _name_graph(train, places)
    queries = [q for q in val if places[q['group']][2]]
    scores = {'shared_name': {}, 'coastal': {}}
    combined, records = {}, []
    for q in queries:
        g, site, start, end = q['group'], q['region'], q['date_min'], q['date_max']
        references = [r for r in train if r['date_min'] <= end and r['date_max'] >= start]
        attested = {r['region'] for r in references if places[r['group']][1]}
        name_links, route_links = {}, {}
        for other in sorted(attested - {site}):
            for a, b, u, v in names.get(frozenset((site, other)), ()):
                if a <= end and b >= start:
                    name_links[other] = dict(training_groups=[u, v], shared_interval=[a, b])
                    break
        eligible = [r for r in references if r['region'] in attested]
        pairs = {'shared_name': _pairs(q, eligible, places, name_links), 'coastal': []}
        if mapping.get(g):
            mapped = [r for r in references if mapping[r['group']]]
            for r in mapped:
                if frozenset((mapping[g], mapping[r['group']])) in edges:
                    route_links[r['region']] = dict(orbis_sites=[mapping[g], mapping[r['group']]])
            pairs['coastal'] = _pairs(q, mapped, places, route_links)
        present = []
        for layer, matches in pairs.items():
            if matches:
                contrast = tuple(fmean(m[k] for m in matches) for k in ('linked_mean', 'control_mean'))
                scores[layer][g] = contrast
                present.append(contrast)
        if present:
            combined[g] = tuple(map(fmean, zip(*present)))
            records.append(dict(group=g, site=site, layers=pairs))
    write_records(output / 'historical-links.jsonl', records)
    layers = {name: networks._result(queries, comparisons, name) for name, comparisons in scores.items()}
    if route_path is None:
        layers['coastal']['reason'] = 'No verified ORBIS source provided.'
    return networks._result(queries, combined,
                            'Mean over available date-overlapping layers per query, compared with unlinked sites '
                            'at similar distance. Tagged personal names removed. Neither shared spellings nor '
                            'modelled coastal links establish cultural contact, trade or migration.',
                            layers=layers, both_layers=len(set(scores['shared_name']) & set(scores['coastal'])),
                            training_name_edges=len(names), orbis_mapped_training=sum(bool(mapping.get(r['group'])) for r in train),
                            orbis_mapped_validation=sum(bool(mapping.get(r['group'])) for r in queries),
                            orbis_revision=routes.REVISION if sites else None)


def run(train, val, snapshot, route_path, seed, output):
    rows = train + val
    if len(set(r['group'] for r in rows)) != len(rows) or any(
            r['split'] != side for side, bank in [('train', train), ('validation', val)] for r in bank):
        raise ValueError('Expected disjoint training and validation groups')
    ids = [key for r in rows for key in set(r.get('ids', ())) | set(r.get('sequence_ids', ()))]
    if len(set(ids)) != len(ids):
        raise ValueError('Record present in multiple groups')
    places = networks._places(rows, snapshot) if snapshot is not None else None
    train, val = ([r for r in bank if _catalogued(r, places)] for bank in (train, val))
    if len({(r['date_basis'], r['region_basis']) for r in train + val}) > 1:
        raise ValueError('Mixed place or date definitions')
    return dict(P24=_place_time(train, val, places, output),
                P25=_graph(train, val, places, snapshot, route_path, output))
