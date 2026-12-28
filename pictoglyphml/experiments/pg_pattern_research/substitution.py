"""P93. Can sharing votes between signs in the same frames improve held predictions?"""
import json
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import torch

from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_sign_investigation import aegean
from .context import _contrast

DRAWS = 19
MIX = 0.30


def _frames(rows):
    for r in rows:
        for j, run in enumerate(r['sequences']):
            for i in range(1, len(run)-1):
                key = r['group'], j, i
                frame = run[i-1], run[i+1]
                width = min(5, len(run))
                start = min(max(0, i-2), len(run)-width)
                mask = tuple(run[start:i])+('',)+tuple(run[i+1:start+width])
                yield key, frame, mask, run[i]


def _formulae(train):
    owners = defaultdict(set)
    for row in train:
        for run in row['sequences']:
            for width in (4, 5):
                for i in range(len(run)-width+1):
                    block = list(run[i:i+width])
                    for j in range(1, width-1):
                        mask = tuple(block[:j])+('',)+tuple(block[j+1:])
                        for key in (mask, mask[::-1]):
                            owners[key].add(row['group'])
    return owners


def _links(train):
    contexts = defaultdict(lambda: defaultdict(set))
    totals = Counter()
    for (parent, *_), frame, _, sign in _frames(train):
        contexts[frame][sign].add(parent)
    shared = defaultdict(list)
    for frame, groups in contexts.items():
        totals.update(groups.keys())
        for a, b in combinations(sorted(groups), 2):
            if len(groups[a] | groups[b]) >= 2:
                shared[a, b].append(frame)
    pairs = []
    for (a, b), common in sorted(shared.items()):
        similarity = len(common)/(totals[a]+totals[b]-len(common))
        pairs.append(dict(signs=(a, b), similarity=similarity, shared=len(common), frames=common))
    return sorted(pairs, key=lambda p: (-p['shared'], -p['similarity'], p['signs']))


def _permutations(train, alphabet):
    locations = defaultdict(Counter)
    for row in train:
        for sign in row['tokens']:
            locations[sign][row['meta'].get('site')] += 1
    pools = defaultdict(list)
    for i, sign in enumerate(alphabet):
        counts = locations[sign]
        site = min(counts, key=lambda k: (-counts[k], str(k)))
        if site:
            pools[site, sum(counts.values()).bit_length()].append(i)
    rng = np.random.default_rng(93001)
    perms = np.tile(np.arange(len(alphabet)), (DRAWS+1, 1))
    for group in pools.values():
        perms[1:, group] = rng.permuted(perms[1:, group], axis=1)
    return perms


def _fit(train, device):
    freq = Counter(t for r in train for t in r['tokens'])
    alphabet = sorted(freq)
    ids = {s: i for i, s in enumerate(alphabet)}
    links = _links(train)
    affinity = np.zeros((len(ids), len(ids)))
    for pair in links:
        a, b = map(ids.get, pair['signs'])
        affinity[a, b] = affinity[b, a] = pair['similarity']
    isolated = np.where(affinity.sum(1) == 0)[0]
    affinity[isolated, isolated] = 1
    affinity /= affinity.sum(1, keepdims=True)
    perms = _permutations(train, alphabet)
    maps = torch.as_tensor(affinity[perms[:, :, None], perms[:, None, :]], device=device, dtype=torch.float64)
    counts = defaultdict(Counter)
    for _, (left, right), _, sign in _frames(train):
        for frame in ((left, right), (left, None), (None, right)):
            counts[frame][sign] += 1
    return alphabet, freq, counts, maps, links


def _base(alphabet, freq, counts, frame):
    left, right = frame
    values = [counts.get(k, {}) for k in ((left, right), (left, None), (None, right))]
    mass = np.array([[freq[s], *(c.get(s, 0) for c in values)] for s in alphabet], dtype=np.float64)
    prior, both, first, last = mass.T
    prior /= prior.sum()
    sides = first+last
    backoff = (sides+2*prior)/(sides.sum()+2)
    return prior, (both+2*backoff)/(both.sum()+2)


def _score(train, held, device):
    owners = _formulae(train)
    batches = defaultdict(list)
    for key, frame, mask, target in _frames(held):
        omit = tuple(sorted(owners.get(mask, ())))
        batches[omit].append((key, frame, target))
    records = []
    for omit, queries in batches.items():
        donors = [r for r in train if r['group'] not in omit]
        if not donors:
            for key, frame, target in queries:
                records.append(dict(key=key, frame=frame, target=target, omitted=omit, leaders=[], supported=False,
                                    scores=dict(frequency=0., counts=0., substitution=0., matched=0.)))
            continue
        alphabet, freq, counts, maps, _ = _fit(donors, device)
        raw = [_base(alphabet, freq, counts, frame) for _, frame, _ in queries]
        prior, base = torch.as_tensor(np.array(raw), device=device).unbind(1)
        spread = (1-MIX)*base + MIX*(base @ maps)
        values = torch.cat((prior[None], base[None], spread))
        top = (values.amax(-1, keepdim=True)-values <= 1e-12)
        credits = top.double()/top.sum(-1, keepdim=True)
        ids = {s: i for i, s in enumerate(alphabet)}
        target_ids = torch.tensor([ids.get(q[-1], -1) for q in queries], device=device)
        score = credits[:, torch.arange(len(queries), device=device), target_ids] * (target_ids >= 0)
        leaders = top[2].tolist()
        for (key, frame, target), chosen, result in zip(queries, leaders, score.T.tolist(), strict=True):
            scores = dict(frequency=result[0], counts=result[1], substitution=result[2], matched=float(np.mean(result[3:])))
            records.append(dict(key=key, frame=frame, target=target, omitted=omit, supported=target in ids, scores=scores,
                                leaders=[s for s, yes in zip(alphabet, chosen) if yes]))
    return sorted(records, key=lambda row: row['key'])


def run(phase, data, arm, device, stage):
    if phase != 'P93':
        raise ValueError('Expected P93')
    train, held = aegean.panels(data, 'linear-a', arm)
    records = _score(train, held, device)
    keys = [r['key'] for r in records]
    groups = Counter(k[0] for k in keys)
    digest = fingerprint([json.dumps(k, ensure_ascii=False) for k in keys])
    methods = ('frequency', 'counts', 'substitution', 'matched')
    scores = {m: [r['scores'][m] for r in records] for m in methods}
    comparisons = [_contrast(keys, scores, 'substitution', m) for m in ('counts', 'matched')]
    json_write(stage/'p93.json', dict(candidates=_links(train), records=records, comparisons=comparisons,
                                     parents=len(groups), excluded_any=sum(bool(r['omitted']) for r in records),
                                     unseen=sum(not r['supported'] for r in records), visual='No aligned sign images'))
    rows = []
    for method, values in scores.items():
        for metric, n in (('top1', len(keys)), ('parent_top1', len(groups))):
            row = dict(dataset='linear-a-substitution', method=method, metric=metric, n=n, train_n=len(train), eval_sha256=digest)
            if method == 'substitution':
                row['control'] = 'counts'
            if not n:
                row.update(status='BLOCKED_DATA', reason='No held sign between two neighbours', value=None)
            elif metric == 'top1':
                row['value'] = sum(values)/n
            else:
                row['value'] = sum(v/groups[k[0]] for k, v in zip(keys, values, strict=True))/n
            rows.append(row)
    return rows
