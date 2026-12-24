"""Use known catalogue context to rank editor-attested abbreviation expansions."""
from collections import Counter, defaultdict
from random import Random
from statistics import mean

from .comparisons import blocked, split, write_records


def _match(x, y):
    matches = []
    for key in ('region', 'material'):
        if x[key] and x[key] == y[key]:
            matches.append(key)
    if x['date_min'] is not None and y['date_min'] is not None:
        if x['date_min'] <= y['date_max'] and y['date_min'] <= x['date_max']:
            matches.append('date_overlap')
    return matches


def _rank(occurrences, query, contexts):
    weights, evidence = Counter(), defaultdict(list)
    for group, expansion, ref in occurrences:
        matches = _match(contexts[group], query)
        weights[expansion] += 1 + len(matches)
        evidence[expansion].append(dict(group=group, edition=ref, matches=matches))
    candidates = []
    for expansion in sorted(weights, key=lambda x: (-weights[x], x)):
        refs = sorted(evidence[expansion], key=lambda e: -len(e['matches']))
        candidates.append(dict(reading=expansion, weight=weights[expansion], vote_share=weights[expansion]/weights.total(),
                               support=len(refs), witnesses=refs[:3]))
    return candidates


def evaluate(rows, output, seed):
    train, val = split(rows)
    lookup = defaultdict(dict)
    for row in train:
        for abbr, expansion, ref in row.get('expansions', []):
            lookup[abbr][(row['group'], expansion)] = ref
    matches = {k: [(g, word, ref) for (g, word), ref in entries.items()] for k, entries in lookup.items()}
    queries = [(row, *p) for row in val for p in row.get('expansions', [])]
    if not matches or not queries:
        return blocked('Need editorial abbreviation and expansion pairs on both sides.')
    controls = {a: sorted(Counter(e[1] for e in edges).items(), key=lambda p: (-p[1], p[0]))[0][0] for a, edges in matches.items()}
    contexts = {r['group']: r for r in train if r.get('expansions')}
    records = []
    for row, abbr, truth, ref in queries:
        ranked = _rank(matches.get(abbr, []), row, contexts)
        leader = ranked[0] if ranked else None
        accepted = leader and leader['support'] >= 2 and (len(ranked) == 1 or leader['weight'] > ranked[1]['weight'])
        records.append(dict(group=row['group'], edition=ref, abbreviation=abbr, expected=truth, candidates=ranked,
                            decision='suggest' if accepted else 'abstain', context_free=controls.get(abbr),
                            correct=bool(leader and leader['reading'] == truth), ambiguous=len(ranked) > 1))
    write_records(output / 'editorial-readings.jsonl', records)
    rng = Random(seed)
    permuted = list(contexts.values())
    scores = []
    for _ in range(32):
        rng.shuffle(permuted)
        table = dict(zip(contexts, permuted, strict=True))
        scores.append(mean(bool(abbr in matches and _rank(matches[abbr], row, table)[0]['reading'] == truth)
                           for row, abbr, truth, _ in queries))
    accepted = [r for r in records if r['decision'] == 'suggest']
    ambiguous = [r for r in records if r['ambiguous']]
    def metrics(subset):
        return dict(n=len(subset), top1=mean(r['correct'] for r in subset) if subset else None,
                    context_free=mean(r['context_free'] == r['expected'] for r in subset) if subset else None)
    return dict(status='COMPLETE', **metrics(records), groups=len({r['group'] for r in records}),
                known_abbreviation=mean(bool(r['candidates']) for r in records),
                shuffled_context=mean(scores), ambiguous=metrics(ambiguous), accepted=metrics(accepted),
                note='Suggest a unique leader backed by two training groups. One vote per group and expansion plus one per matching field. Unseen abbreviations count as misses. Editorial readings, not translations.')
