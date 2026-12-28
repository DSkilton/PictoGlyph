"""Frozen motif roles and metadata-conditioned sign completion on fixed SigLA panels."""
import json
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np

from ..pg_accounting_research.context import _scribe
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_sign_investigation import aegean, numbers

FIELDS = ('site', 'period', 'object', 'hand')
SHUFFLES = 39


def _rows(dataset, metric, keys, train_n, scores, focal, control, reason=None):
    digest = fingerprint([json.dumps(key, ensure_ascii=False) for key in keys])
    sizes = Counter(key[0] for key in keys)
    for method, values in scores.items():
        row = dict(dataset=dataset, method=method, metric=metric, n=len(sizes), train_n=train_n, eval_sha256=digest)
        if method == focal:
            row['control'] = control
        if reason or not sizes:
            yield dict(row, status='BLOCKED_DATA', value=None, reason=reason or 'No scoreable windows')
        else:
            score = sum(val / sizes[key[0]] for key, val in zip(keys, values, strict=True)) / len(sizes)
            yield dict(row, value=score)


def _contrast(keys, scores, method, baseline):
    paired = defaultdict(list)
    for (parent, *_), value, control in zip(keys, scores[method], scores[baseline], strict=True):
        paired[parent].append(value - control)
    if len(paired) < 2:
        return None
    changes = np.array([np.mean(points) for points in paired.values()])
    rng = np.random.default_rng(9294)
    draws = rng.choice(changes, (1000, len(changes))).mean(axis=1)
    return dict(method=method, baseline=baseline, parents=len(changes), gain=float(changes.mean()),
                parent_bootstrap_95=np.quantile(draws, [.025, .975]).tolist())


def _role(items, start, stop):
    words = [a['word'] for a in items[start:stop]]
    if None in words:
        return 'unknown'
    if len(set(words)) > 1:
        return 'crosses_words'
    if (start and items[start-1]['word'] == words[0]) or (stop < len(items) and items[stop]['word'] == words[0]):
        return 'within_longer_word'
    return 'whole_word'


def _windows(rows, docs):
    for r in rows:
        group = r['group']
        runs = []
        for face in docs[group]:
            items = face['attestations']
            stream = enumerate(map(aegean.sign, items))
            for valid, chunk in groupby(stream, key=lambda pair: pair[1] is not None):
                if not valid:
                    continue
                indices, signs = zip(*chunk)
                runs.append(list(signs))
                for start, offset in enumerate(indices):
                    for width in range(2, min(5, len(signs)-start)+1):
                        end = start + width
                        role = _role(items, offset, offset+width)
                        if start == 0:
                            pos = 'entire_run' if end == len(signs) else 'start'
                        else:
                            pos = 'end' if end == len(signs) else 'interior'
                        yield dict(group=group, key=(group, len(runs), start, width), object=r['meta'].get('object'),
                                   signs=signs[start:end], position=pos, role=role)
        if runs != r['sequences']:
            raise ValueError('Annotated stream differs from frozen sign runs')


def _roles(train, held, patterns, docs, stage, device):
    import torch

    fitting = list(_windows(train, docs))
    panel = list(_windows(held, docs))
    known = [v for v in panel if v['role'] != 'unknown']
    by_length, by_position, by_form = defaultdict(list), defaultdict(list), defaultdict(list)
    support = defaultdict(set)
    for v in fitting:
        signs, kind = v['signs'], v['object']
        support[signs, kind].add(v['group'])
        if v['role'] != 'unknown':
            y = int(v['role'] == 'whole_word')
            by_length[len(signs)].append(y)
            by_position[len(signs), v['position']].append(y)
            by_form[signs, kind].append(y)
    matches = {}
    for (signs, kind), groups in support.items():
        if signs not in patterns or not kind or not by_form.get((signs, kind)):
            continue
        candidates = [key for key, peers in support.items()
                      if key[0] not in patterns and by_form.get(key) and len(key[0]) == len(signs) and key[1] == kind
                      and len(groups)/2 <= len(peers) <= len(groups)*2]
        if candidates:
            matches[signs, kind] = min(candidates, key=lambda k: (abs(len(support[k])-len(groups)), k[0]))

    def estimate(values, prior):
        return (sum(values) + 2*prior)/(len(values)+2)

    predictions = []
    for v in known:
        form = v['signs'], v['object']
        n = len(v['signs'])
        base = estimate(by_position[n, v['position']], estimate(by_length[n], .5))
        specific = estimate(by_form[form], base) if form[0] in patterns and form[1] else base
        match = matches.get(form)
        peer = estimate(by_form[match], base) if match else base
        predictions.append(dict(position=base, motif=specific, matched_control=peer, matched_motif=specific if match else base))
    scores = {}
    y = torch.tensor([int(v['role'] == 'whole_word') for v in known], dtype=torch.float64, device=device)
    for method in ('position', 'motif', 'matched_control', 'matched_motif'):
        p = torch.tensor([r[method] for r in predictions], dtype=torch.float64, device=device)
        scores[method] = (1-(p-y).square()).tolist()
    profiles = []
    for signs in sorted(patterns):
        per_split = {}
        for name, collection in [('training', fitting), ('validation', panel)]:
            rows = [v for v in collection if v['signs'] == signs]
            per_split[name] = dict(parents=len({v['group'] for v in rows}), windows=len(rows),
                                   positions=Counter(v['position'] for v in rows), boundaries=Counter(v['role'] for v in rows))
        profiles.append(dict(signs=signs, **per_split))
    controls = [dict(signs=k[0], object=k[1], support=len(support[k]), matched=m[0], matched_support=len(support[m]))
                for k, m in sorted(matches.items())]
    counts = dict(windows=len(panel), unknown=len(panel)-len(known), known=len(known),
                  nominated=sum(v['signs'] in patterns for v in known),
                  matched=sum((v['signs'], v['object']) in matches for v in known))
    audit = [dict(v, predictions=p) for v, p in zip(known, predictions) if v['signs'] in patterns]
    keys = [v['key'] for v in known]
    comparisons = [_contrast(keys, scores, 'motif', 'position')]
    if counts['matched']:
        comparisons.append(_contrast(keys, scores, 'matched_motif', 'matched_control'))
    json_write(stage/'p92.json', dict(profiles=profiles, controls=controls, coverage=counts, cases=audit,
                                     comparisons=comparisons))
    rows = list(_rows('linear-a-boundaries', 'parent_one_minus_brier', keys,
                      len(train), scores, 'motif', 'position'))
    for row in rows:
        if row['method'].startswith('matched'):
            if not counts['matched']:
                row.update(status='BLOCKED_DATA', reason='No matched validation windows', value=None)
            if row['method'] == 'matched_motif':
                row['control'] = 'matched_control'
    return rows


def _metadata(rows, docs):
    for r in rows:
        key = r['group']
        hand = _scribe(docs.get(key, []), key.split(':')[1].split()[0])
        yield dict(r, meta=dict(r['meta'], hand=hand))


def _shuffles(train, draws):
    buckets = defaultdict(list)
    for i, r in enumerate(train):
        buckets[len(r['tokens']).bit_length()].append(i)
    rng = np.random.default_rng(9401)
    permutations = np.tile(np.arange(len(train)), (draws+1, 1))
    for indices in buckets.values():
        permutations[1:, indices] = rng.permuted(permutations[1:, indices], axis=1)
    return permutations


def _examples(rows, prefixes):
    for idx, r in enumerate(rows):
        for j, run in enumerate(r['sequences']):
            for i in range(1, len(run)):
                suffixes = [tuple(run[i-k:i]) for k in range(1, min(4, i)+1)]
                observed = [s for s in suffixes if s in prefixes] if prefixes is not None else suffixes[:1]
                yield idx, (r['group'], j, i), observed, run[i]


def _predict(train, held, prefixes, fields, device, draws=0):
    import torch

    def tensor(values):
        return torch.as_tensor(values, device=device, dtype=torch.float64)

    vocab = sorted({x for r in train for x in r['tokens']})
    ids = {x: i for i, x in enumerate(vocab)}
    prior = tensor([sum(r['tokens'].count(x) for r in train) for x in vocab])
    prior /= prior.sum()
    donors = defaultdict(lambda: defaultdict(Counter))
    for i, _, options, target in _examples(train, prefixes):
        for prefix in options:
            donors[prefix][i][target] += 1
    methods = ['inventory', 'text', 'combined']
    if draws:
        methods.extend(['shuffled', *('without_'+key for key in fields), *('only_'+key for key in fields)])
    keys, details = [], []
    names = [m for m in methods if m != 'shuffled']
    scores = {name: [] for name in methods}
    shuffles = _shuffles(train, draws)
    for i, key, options, target in _examples(held, prefixes):
        prefix = options[-1] if options else ()
        group = donors.get(prefix, {})
        probs = {m: prior for m in methods}
        if group:
            starts = list(group)
            candidates = tensor([[counts[x] for x in vocab] for counts in group.values()])
            candidates /= candidates.sum(1, keepdim=True)
            query = held[i]['meta']
            match = tensor([[[int(bool(query.get(k)) and query[k] == train[j]['meta'].get(k))
                               for k in fields] for j in perm] for perm in shuffles[:, starts]])

            def fit(weights):
                weights = weights / weights.mean(-1, keepdim=True)
                return (weights @ candidates + 2*prior)/(weights.sum(-1, keepdim=True)+2)

            total = match.sum(-1)
            probs.update(text=fit(torch.ones_like(total[0])), combined=fit(1+total[0]))
            if draws:
                probs['shuffled'] = fit(1+total[1:])
                for j, attr in enumerate(fields):
                    probs['without_'+attr] = fit(1+total[0]-match[0, :, j])
                    probs['only_'+attr] = fit(1+match[0, :, j])
        predictions = torch.stack([probs[m] for m in names])
        top = predictions.argmax(-1).tolist()
        predicted = {m: vocab[top[n]] for n, m in enumerate(names[:3])}
        if draws:
            predictions = torch.cat((predictions, probs['shuffled'].reshape(-1, len(vocab))))
        actual = predictions[:, ids[target]] if target in ids else 0.
        credit = (1-predictions.square().sum(-1))/2+actual
        values = dict(zip(names, credit[:len(names)].tolist()))
        if draws:
            values['shuffled'] = credit[len(names):].mean().item()
        for method, value in values.items():
            scores[method].append(value)
        keys.append(key)
        details.append(dict(key=key, prefix=prefix, support=len(group), target=target, top=predicted,
                            text=values['text'], combined=values['combined'],
                            donors=[train[j]['group'] for j in group]))
    return keys, scores, details


def _transfer(train, held, field, device):
    levels = sorted({r['meta'][field] for r in held if r['meta'].get(field)})
    keys, details, scores = [], [], defaultdict(list)
    for level in levels:
        source = [r for r in train if r['meta'].get(field) and r['meta'][field] != level]
        queries = [r for r in held if r['meta'].get(field) == level]
        if len(source) < 2:
            return [], {}, [], 'Too few outside training parents'
        local_keys, local_scores, cases = _predict(source, queries, None, [f for f in FIELDS if f != field], device)
        keys.extend(local_keys)
        for method, values in local_scores.items():
            scores[method].extend(values)
        details.append(dict(level=level, outside=len(source), parents=len(queries), n=len(cases),
                            covered=sum(c['support']>0 for c in cases)))
    reason = None if sum(d['covered']>0 for d in details) >= 2 else 'Need context support in at least two outside groups'
    return keys, scores, details, reason


def _completion(train, held, patterns, cache, stage, device):
    docs = numbers._tablets(json.loads((cache/numbers.FILE).read_bytes()))
    train, held = [list(_metadata(rows, docs)) for rows in (train, held)]
    prefixes = {p[:-1] for p in patterns}
    keys, scores, cases = _predict(train, held, prefixes, FIELDS, device, SHUFFLES)
    metric = 'parent_one_minus_half_brier'
    rows = list(_rows('linear-a-completion', metric, keys, len(train), scores, 'combined', 'text'))
    transfers = {}
    for field in ('site', 'hand'):
        query, score, transfers[field], reason = _transfer(train, held, field, device)
        if not score:
            score = dict(inventory=[], text=[], combined=[])
        rows.extend(_rows('linear-a-other-'+field, metric, query, len(train), score, 'combined', 'text', reason))
    audit = []
    for signs in sorted(patterns):
        queries = [case for case in cases if case['prefix'] == signs[:-1]]
        audit.append(dict(signs=signs, opportunities=len(queries), hits=sum(c['target']==signs[-1] for c in queries),
                          parents=len({c['key'][0] for c in queries})))
    coverage = {key: dict(train=sum(bool(r['meta'].get(key)) for r in train),
                          validation=sum(bool(r['meta'].get(key)) for r in held)) for key in (*FIELDS, 'material')}
    comparisons = [_contrast(keys, scores, 'combined', name) for name in ('text', 'shuffled')]
    json_write(stage/'p94.json', dict(comparisons=comparisons, patterns=audit, queries=len(keys), backoff=sum(not c['support'] for c in cases),
                                     coverage=coverage, transfers=transfers, cases=cases))
    return rows


def run(phase, data, arm, device, stage):
    train, held = aegean.panels(data, 'linear-a', arm)
    patterns = {tuple(p['signs']) for p in data['shortlist']['patterns']}
    if any(not 2 <= len(p) <= 5 for p in patterns):
        raise ValueError('Expected motifs with two to five signs')
    if phase == 'P92':
        return _roles(train, held, patterns, aegean.sigla_docs(data['cache']), stage, device)
    if phase == 'P94':
        return _completion(train, held, patterns, data['cache'], stage, device)
    raise ValueError('Expected P92 or P94')
