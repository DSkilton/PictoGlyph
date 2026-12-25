"""Rank missing letters using local order, sign co-occurrence and catalogue context."""
from collections import Counter, defaultdict
from functools import lru_cache
import json

import numpy as np

from .design import blocked, fingerprint

BASIC = set('ABCDEFGHIJKLMNOPQRSTUVWXYZͱαβγδεζηθικλμνξοπρστυφχψωϙϛϝϲ')


def fields(row):
    result = []
    for key in ('region', 'material'):
        if row.get(key):
            result.append((key, row[key]))
    a, b = row.get('date_min'), row.get('date_max')
    if a is not None and b is not None and a // 200 == b // 200:
        result.append(('period', a // 200))
    return tuple(result)


def _normal(x):
    return x / x.sum(axis=-1, keepdims=True)


def _changes(actual, before, after):
    return dict(top1=float(after.mean()), fixed=int((after & ~before).sum()), broken=int((before & ~after).sum()),
                support=int((actual >= 0).sum()))


class Evidence:
    def __init__(self, rows, seed):
        self.labels = sorted(set(t for r in rows for t in r['tokens']))
        self.index = {label: i for i, label in enumerate(self.labels)}
        self.prior = np.full(len(self.labels), 0.5)
        self.counts = defaultdict(lambda: np.zeros(len(self.labels)))
        self.witness = defaultdict(list)
        perm = np.random.default_rng(seed).permutation(len(rows))
        for r, j in zip(rows, perm):
            counts = np.array([0.] * len(self.labels))
            for t, n in Counter(r['tokens']).items():
                counts[self.index[t]] = n
            self.prior += counts
            for t in np.flatnonzero(counts):
                links = counts > 0
                links[t] = counts[t] >= 2
                self.counts['edge', self.labels[t]] += links
            for key in fields(r):
                self.counts[key] += counts
            for key in fields(rows[j]):
                self.counts['shuffled', key] += counts
            for seq in r['sequences']:
                for i in range(1, len(seq) - 1):
                    l, t, h = seq[i-1:i+2]
                    for pair in ((l, h), (l, None), (None, h)):
                        self.counts['pair', pair][self.index[t]] += 1
                    witnesses = self.witness[l, h, t]
                    if len(witnesses) < 3 and r['group'] not in witnesses:
                        witnesses.append(r['group'])
        self.prior = _normal(self.prior)

    @lru_cache(maxsize=4096)
    def local(self, left, right):
        def pair(a, b):
            return self.counts.get(('pair', (a, b)), 0)
        backoff = _normal(5*self.prior + pair(left, None) + pair(None, right))
        sequence = _normal(5*backoff + pair(left, right))
        graph = _normal(5*self.prior + self.counts.get(('edge', left), 0) + self.counts.get(('edge', right), 0))
        return sequence, graph

    def metadata(self, row, shuffle=False, restrict=None):
        keys = [('shuffled', k) if shuffle else k for k in fields(row) if restrict is None or k[0] == restrict]
        estimates = [_normal(self.counts[k] + 50*self.prior) for k in keys if k in self.counts]
        return np.mean(estimates, axis=0) if estimates else self.prior


def rendered(letters, labels, seed):
    from .visual import render
    base = sorted(BASIC)
    templates = np.stack([render(x).reshape(8, 4, 8, 4).mean((1, 3)).ravel() for x in base])
    index = {x: i for i, x in enumerate(base)}
    ok = np.array([x in index for x in letters])
    targets = np.array([x in index for x in labels])
    out = np.zeros((len(letters), len(labels)))
    if not ok.any() or not targets.any():
        return out, ok
    rng = np.random.default_rng(seed)
    truth = templates[[index.get(x, 0) for x in letters]]
    visible = rng.random(truth.shape) >= .60
    observed = truth + rng.normal(0, .20, truth.shape)
    library = templates[[index[x] for x in labels if x in index]]
    diff = (visible * observed**2).sum(1, keepdims=True) - 2*(visible * observed) @ library.T + visible @ (library**2).T
    score = -diff / .42
    out[:, targets] = score - score.max(1, keepdims=True)
    out[:, ~targets] = -6.
    out[~ok] = 0.
    return out, ok


def run(train, val, seed, output):
    if not all(r.get('ordered') for r in train+val):
        return blocked('Missing verified sign order')
    if len(set(r['group'] for r in train+val)) != len(train)+len(val) or any(
            r['split'] != side for side, rows in [('train', train), ('validation', val)] for r in rows):
        raise ValueError('Disjoint development groups required')
    model = Evidence(train, seed)
    queries = [(i, j, k, seq[k-1], seq[k], seq[k+1]) for i, r in enumerate(val)
               for j, seq in enumerate(r['sequences']) for k in range(1, len(seq)-1)]
    if not queries or len(model.labels) < 2:
        return blocked('Too few ordered letters')
    group = np.array([q[0] for q in queries])
    actual = np.array([model.index.get(q[4], -1) for q in queries])
    context = np.stack([model.metadata(r) for r in val])[group]
    shuffle = np.stack([model.metadata(r, True) for r in val])[group]
    sequence, graph = np.stack([model.local(q[3], q[5]) for q in queries], axis=1)
    glyph, rendered_ok = rendered([q[4] for q in queries], model.labels, seed)
    local = np.log(sequence)
    relation = .25*np.log(graph / model.prior)
    extra = .35*np.log(context / model.prior)
    integrated = local + relation + extra
    models = dict(frequency=np.broadcast_to(np.log(model.prior), local.shape), sequence=local, metadata_only=np.log(context),
                  sequence_graph=local+relation, sequence_metadata=local+extra, hidden_integrated=integrated,
                  shuffled_metadata=local+relation+.35*np.log(shuffle / model.prior),
                  rendered_only=glyph+np.log(model.prior), rendered_sequence=glyph+local, rendered_integrated=glyph+integrated)
    models['sequence_shuffled'] = local + .35*np.log(shuffle / model.prior)
    for field in ('region', 'material', 'period'):
        estimates = np.stack([model.metadata(r, restrict=field) for r in val])[group]
        models['sequence_' + field] = local + .35*np.log(estimates / model.prior)
    before = local.argmax(1) == actual
    scores = {name: _changes(actual, before, m.argmax(1) == actual) for name, m in models.items()}
    full = integrated.argmax(1) == actual
    scores['rendered_integrated']['vs_rendered_sequence'] = _changes(actual, models['rendered_sequence'].argmax(1) == actual,
                                                                     models['rendered_integrated'].argmax(1) == actual)
    delta = full.astype(float) - before
    counts = np.bincount(group)
    gains = np.bincount(group, delta)[counts > 0] / counts[counts > 0]
    rng = np.random.default_rng(seed)
    resample = rng.integers(0, len(gains), size=(1000, len(gains)))
    uncertainty = np.quantile(gains[resample].mean(1), [.025, .975]).tolist()
    for name, m in models.items():
        change = (m.argmax(1) == actual).astype(float) - before
        paired = np.bincount(group, change)[counts > 0] / counts[counts > 0]
        scores[name].update(equal_group_gain=float(paired.mean()),
                            group_bootstrap_95=np.quantile(paired[resample].mean(1), [.025,.975]).tolist())
    top = np.argsort(-integrated, axis=1, kind='stable')[:, :3]
    probs = _normal(np.exp(integrated - integrated.max(1, keepdims=True)))
    accepted = np.zeros(len(queries), dtype=bool)
    sample = Counter()
    with (output/'readings.jsonl').open('w', encoding='utf8') as stream:
        for z, (i, j, k, left, t, right) in enumerate(queries):
            best = top[z, 0]
            witnesses = model.witness.get((left, right, model.labels[best]), [])
            accepted[z] = probs[z, best] > .5 and len(witnesses) >= 2
            category = 'fixed' if delta[z] > 0 else 'broken' if delta[z] < 0 else 'stable'
            if sample[category] >= 60:
                continue
            sample[category] += 1
            alternatives = [dict(letter=model.labels[a], score=float(probs[z, a]), sequence=float(sequence[z, a]),
                                 graph_log_adjustment=float(relation[z, a]), metadata_log_adjustment=float(extra[z, a]),
                                 witnesses=model.witness.get((left, right, model.labels[a]), [])) for a in top[z]]
            result = dict(group=val[i]['group'], segment=j, position=k, visible=[left,right], actual=t,
                          context=fields(val[i]), result=category, accepted=bool(accepted[z]), ranked=alternatives)
            print(json.dumps(result, ensure_ascii=False), file=stream)
    model.local.cache_clear()
    return dict(status='COMPLETE', metric='masked_top1', value=scores['hidden_integrated']['top1'],
                baseline=scores['sequence']['top1'], n=len(queries), groups=len(gains), supported=int((actual >= 0).sum()),
                validation_keys_sha256=fingerprint([f"{val[i]['group']}:{j}:{k}" for i,j,k,*_ in queries]),
                equal_group_gain=float(gains.mean()), group_bootstrap_95=uncertainty,
                ablations=scores, synthetic_visual_cases=int(rendered_ok.sum()), coverage=float(accepted.mean()),
                accepted_top1=float(full[accepted].mean()) if accepted.any() else None,
                note='Hidden letter accuracy against sequence alone. Rendered ablations use synthetic modern type, not photographs. Known catalogue context can reflect editorial judgements.')
