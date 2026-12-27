"""P37 and P38. Translation alignment on paired passages using Ugarit word links."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import re
from statistics import fmean
import unicodedata

import numpy as np

from ..pg_context_learning import roles
from ..pg_rosetta_research import align

LANGUAGES = ('lat', 'eng', 'por')
PIVOT_COUNT = 787
EXPECTED = {'lat': 1071, 'eng': 2338, 'por': 1557}


def _forms(text):
    return tuple(''.join(c for c in unicodedata.normalize('NFKD', w.casefold()) if c.isalpha()) for w in text.split())


def _strict(source, target, codes):
    """Take the degree before excluding punctuation or possible links."""
    edges = {}
    for code in codes.split():
        match = re.fullmatch(r'(\d+)-(\d+)([SP])', code)
        if not match:
            raise ValueError('Malformed Ugarit alignment')
        i, j = map(int, match.groups()[:2])
        if i >= len(source) or j >= len(target) or (i, j) in edges:
            raise ValueError('Invalid or repeated Ugarit alignment')
        edges[i, j] = match[3]
    left = Counter(i for i, _ in edges)
    right = Counter(j for _, j in edges)
    return {(i, j) for (i, j), kind in edges.items() if kind == 'S' and left[i] == right[j] == 1
            and source[i] and target[j]}


@dataclass(frozen=True)
class Passage:
    rows: tuple
    group: str
    tokens: tuple
    links: tuple


def _inventory(records):
    """Connect entire passages transitively by either text, before looking at alignments."""
    if set(records) != set(LANGUAGES):
        raise ValueError('Expected Latin, English and Portuguese alignments')
    parents, paired, via = {}, defaultdict(list), defaultdict(lambda: defaultdict(list))

    def find(k):
        parents.setdefault(k, k)
        while k != parents[k]:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    for lang in LANGUAGES:
        for n, row in enumerate(records[lang]):
            g, t = row['grc'], row[lang]
            words = _forms(g), _forms(t)
            if not all(map(any, words)):
                raise ValueError('Empty Ugarit passage')
            a, b = (find(roles._digest(list(filter(bool, text)))) for text in words)
            parents[max(a, b)] = min(a, b)
            paired[lang, g, t].append((n, row['alignment']))
            via[g][lang].append(t)

    pairs, pivots, lookup = defaultdict(list), [], {}
    for (lang, g, t), copies in paired.items():
        words = _forms(g), _forms(t)
        links = set.intersection(*(_strict(*words, code) for _, code in copies))
        group = find(roles._digest(list(filter(bool, words[0]))))
        p = Passage(tuple(n for n, _ in copies), group, words, tuple(sorted(links)))
        pairs[lang].append(p)
        lookup[lang, g, t] = p
    for g, texts in sorted(via.items()):
        if len(texts['eng']) != 1 or len(texts['por']) != 1:
            continue
        x, y = (lookup[lang, g, texts[lang][0]] for lang in ('eng', 'por'))
        a, b = dict(x.links), dict(y.links)
        links = tuple((a[i], b[i], i) for i in sorted(a.keys() & b.keys()))
        if links:
            pivots.append(Passage(x.rows + y.rows, x.group, (x.tokens[1], y.tokens[1], x.tokens[0]), links))
    return pairs, pivots, sorted({find(k) for k in parents})


def _fit(train, held, a, b, device, shuffle=False):
    """The P32 encoder sees training links and all candidate forms, never evaluation links."""
    links = [(p.tokens[a][idx[a]], p.tokens[b][idx[b]]) for p in train for idx in p.links]
    vocab = [sorted({w for p in held for w in p.tokens[k]}) for k in (a, b)]
    if any(len(set(side)) < 2 for side in zip(*links)) or not links:
        raise ValueError('Insufficient linked training forms')
    scores, valid = roles._projections(links, vocab, device, shuffle)
    left, right = ({word: i for i, word in enumerate(words)} for words in vocab)

    def predict(words):
        ij = np.ix_([left[w] for w in words[a]], [right[w] for w in words[b]])
        return scores[ij], valid[ij]

    return predict


def _through(left, right, shift=False):
    """Best shared Greek occurrence. A rotated second leg disrupts the pivot correspondence."""
    x, a = left
    y, b = right
    if shift:
        common = np.flatnonzero(a.any(axis=0) & b.any(axis=1))
        ordering = np.arange(y.shape[0])
        ordering[common] = np.roll(common, len(common) // 2)
        y, b = y[ordering], b[ordering]
    viable = a[:, :, None] & b[None, :, :]
    paths = (x[:, :, None] + y[None, :, :]) * .5
    valid = viable.any(axis=1)
    best = np.where(viable, paths, -np.inf).max(axis=1)
    return np.where(valid, best, 0.), valid


def _ranker(train, held, device, pivot):
    direct = _fit(train, held, 0, 1, device)
    if pivot:
        first = _fit(train, held, 0, 2, device)
        second = _fit(train, held, 2, 1, device)
    else:
        shuffled = _fit(train, held, 0, 1, device, shuffle=True)

    def rank(tokens):
        source, target = tokens[:2]
        visible = np.outer(np.array(source) != '', np.array(target) != '')
        position = -5 * align.relative_distance(len(source), len(target))
        raw, support = direct(tokens)
        scores = {'chance': (np.zeros_like(position), visible), 'position': (position, visible),
                  'direct': (raw, support), 'direct_position': (raw + position, support)}
        if pivot:
            leg1, leg2 = first(tokens), second(tokens)
            bridge, via = _through(leg1, leg2)
            broken, valid = _through(leg1, leg2, shift=True)
            scores.update(pivot=(bridge, via), pivot_position=(bridge + position, via),
                          rotated_pivot_position=(broken + position, valid),
                          fusion_position=((raw + bridge) * .5 + position, support & via))
        else:
            noise, valid = shuffled(tokens)
            scores['shuffled_position'] = (noise + position, valid)
        return scores

    return rank


def _score(scores, i, j, reverse):
    result = {}
    for method, (matrix, possible) in scores.items():
        line, valid = (matrix[:, j], possible[:, j]) if reverse else (matrix[i], possible[i])
        winners, top1, top3 = roles._credit(line, valid, i if reverse else j)
        result[method] = {'winners': winners if method != 'chance' else None, 'abstain': not winners,
                          'top1': top1, 'top3': top3}
    return result


def _metrics(dataset, cases, counts):
    fingerprint = roles._digest([(row['fold'], row['rows'], row['text_sha256'], row['indices']) for row in cases])
    rows = []
    for method in cases[0]['methods']:
        values = [row['methods'][method] for row in cases]
        groups = defaultdict(list)
        for row, result in zip(cases, values):
            groups[row['group']].append(result['top1'])
        for metric in ('top1', 'top3', 'equal_group_top1'):
            score = fmean(map(fmean, groups.values())) if metric == 'equal_group_top1' else fmean(v[metric] for v in values)
            rows.append(dict(dataset=dataset, method=method, metric=metric, value=score, eval_sha256=fingerprint,
                             n=len(cases), train_n=fmean(counts), train_links_by_fold='/'.join(map(str, counts)),
                             abstentions=sum(v['abstain'] for v in values), groups=len(groups)))
    return rows


def _run(data, arm, device, output, pivot):
    if arm not in align.ARMS:
        raise ValueError('Unknown Ugarit arm')
    pairs, pivots, groups = _inventory(data['gold'])
    if {s: sum(len(p.links) for p in ps) for s, ps in pairs.items()} != EXPECTED or sum(len(p.links) for p in pivots) != PIVOT_COUNT:
        raise ValueError('Unexpected Ugarit inventory')
    panels = {('eng', 'por'): pivots} if pivot else {('grc', lang): ps for lang, ps in pairs.items()}
    audit, summary = [], []
    with (output/'predictions.jsonl').open('x', encoding='utf-8') as f:
        for languages, panel in panels.items():
            counts, cases, seen = [], [[], []], set()
            for fold in range(align.FOLDS):
                train_ids, test_ids = align.partition(groups, fold, arm)
                if seen.intersection(test_ids) or set(train_ids).intersection(test_ids):
                    raise ValueError('Ugarit passage leakage')
                seen.update(test_ids)
                train = [p for p in panel if p.group in train_ids and p.links]
                held = [p for p in panel if p.group in test_ids and p.links]
                counts.append(sum(len(p.links) for p in train))
                audit.append(dict(languages=languages, fold=fold, train_groups=train_ids, held_groups=test_ids,
                                  train_rows=[p.rows for p in train], held_rows=[p.rows for p in held], train_links=counts[-1]))
                rank = _ranker(train, held, device, pivot)
                for p in held:
                    scores = rank(p.tokens)
                    stamp = roles._digest(p.tokens)
                    for indices in p.links:
                        i, j = indices[:2]
                        for rev in (0, 1):
                            names = languages[::-1] if rev else languages
                            case = dict(direction=names, fold=fold, group=p.group, rows=p.rows, text_sha256=stamp,
                                        indices=indices, methods=_score(scores, i, j, rev))
                            cases[rev].append(case)
                            print(json.dumps(case, allow_nan=False, separators=(',', ':')), file=f)
            if seen != set(groups) or len(cases[0]) != sum(len(p.links) for p in panel):
                raise ValueError('Incomplete Ugarit cross-validation')
            for section in cases:
                dataset = ('derived-' if pivot else 'ugarit-') + '-'.join(section[0]['direction'])
                summary.extend(_metrics(dataset, section, counts))
    (output/'folds.json').write_text(json.dumps(audit), encoding='utf-8')
    return summary


def p37(data, arm, device, output):
    return _run(data, arm, device, output, False)


def p38(data, arm, device, output):
    return _run(data, arm, device, output, True)
