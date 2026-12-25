"""P22–P23 · Recovery of translation cues on damaged Greek letter sequences."""
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ..pg_contextual_research import isicily
from ..pg_integrated_research import bridge, design, reasoning, semantics

TOPICS = {k: set(v.split()) for k, v in semantics.CUES.items()}
REPAIRS = ('sequence', 'sequence_metadata', 'integrated')
MIX = 'sequence75_damaged25'


def _targets(records):
    return np.array([[bool(set(r[3].split()) & words) for words in TOPICS.values()] for r in records])


def _readings(bank, held, queries, seed):
    model = reasoning.Evidence(bank, seed)
    index = {r['group']: r for r in held}
    variants = [bridge.variants(model, index[g], identity) for g, identity, _, _ in queries]
    model.local.cache_clear()
    if any(v['clean'] != q[2] for v, q in zip(variants, queries, strict=True)):
        raise ValueError('Cue query does not match the primary edition')
    return {key: [v[key] for v in variants] for key in variants[0]}


def _predict(fit, readings, seed, controls=False):
    targets = _targets(fit)
    keys = list(readings)
    texts = [t for k in keys for t in readings[k]]
    x, q = semantics._features(*semantics._opaque([r[2] for r in fit], texts, seed))
    matrices = dict(zip(keys, np.split((q @ x.T).toarray() ** 2, len(keys)), strict=True))

    def retrieve(weights, labels):
        return (weights @ labels + labels.mean(0)) / (weights.sum(1, keepdims=True) + 1)

    def mix(d):
        return .75*d['sequence'] + .25*d['damaged']

    take = np.arange(q.shape[0]).reshape(len(keys), -1)[[keys.index('sequence'), keys.index('damaged')]]
    inputs = q[take.ravel()]

    def specialists(labels):
        scores = np.tile(labels.mean(0), (inputs.shape[0], 1))
        for i, y in enumerate(labels.T):
            if y.any() and not y.all():
                model = LogisticRegression(class_weight='balanced', solver='liblinear', random_state=seed, max_iter=500)
                scores[:, i] = model.fit(x, y).predict_proba(inputs)[:, 1]
        a, b = np.split(scores, 2)
        return .75*a + .25*b

    methods = {k: retrieve(w, targets) for k, w in matrices.items()}
    methods[MIX] = mix(methods)
    methods['specialists'] = specialists(targets)
    if controls:
        methods['pool3'] = np.mean([methods[k] for k in REPAIRS], axis=0)
        methods['pool4'] = np.mean([methods[k] for k in (*REPAIRS, 'damaged')], axis=0)
        shuffled = targets[np.random.default_rng(seed).permutation(len(targets))]
        methods['shuffled_mix'] = mix({k: retrieve(matrices[k], shuffled) for k in ('damaged', 'sequence')})
        methods['shuffled_specialists'] = specialists(shuffled)
    return methods


def _routes(train, anchors, seed):
    """Compare held-out positive/negative pairs within each fold of training groups."""
    groups = sorted({r[0] for r in anchors}, key=lambda g: design.fingerprint([str(seed), 'cue', g]))
    scores = {topic: [] for topic in TOPICS}
    if len(groups) >= 5:
        for j in range(5):
            held = set(groups[j::5])
            bank, val = [r for r in train if r['group'] not in held], [r for r in train if r['group'] in held]
            fit, queries = [r for r in anchors if r[0] not in held], [r for r in anchors if r[0] in held]
            readings = _readings(bank, val, queries, seed)
            pred = _predict(fit, {k: readings[k] for k in ('damaged', 'sequence')}, seed)
            truth, y = _targets(queries), _targets(fit)
            for i, topic in enumerate(TOPICS):
                if y[:, i].all() or not y[:, i].any():
                    continue
                pairs = int(truth[:, i].sum() * (~truth[:, i]).sum())
                if pairs:
                    a, b = (roc_auc_score(truth[:, i], pred[key][:, i]) for key in (MIX, 'specialists'))
                    scores[topic].append((pairs, a, b))
    routes = {}
    for topic, values in scores.items():
        n = sum(row[0] for row in values)
        a, b = (float(sum(row[0]*row[i] for row in values)/n) if n else None for i in (1, 2))
        use = len(values) >= 3 and b > a
        routes[topic] = dict(folds=len(values), pairs=n, oof_mix_auc=a, oof_specialist_auc=b,
                             choice='specialists' if use else MIX)
    return routes


def _interval(queries, truth, after, before, seed, draws=10000):
    """Resample whole query groups, keeping each cue and each prediction paired."""
    unique, inverse = np.unique([row[0] for row in queries], return_inverse=True)
    n = len(unique)
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=draws)[:, inverse].astype(float)
    gains = []
    for y, new, old in zip(truth.T, after.T, before.T, strict=True):
        if y.all() or not y.any():
            continue
        pos, neg = w[:, y], w[:, ~y]
        def credit(s):
            return .5*np.sign(s[y, None] - s[None, ~y])
        improved = ((pos @ (credit(new)-credit(old)))*neg).sum(axis=1)
        pairs = pos.sum(axis=1)*neg.sum(axis=1)
        gains.append(np.divide(improved, pairs, out=np.full(draws, np.nan), where=pairs > 0))
    macro = np.mean(gains, axis=0)
    valid = macro[np.isfinite(macro)]
    return dict(draws=draws, valid_draws=len(valid), ci95=np.quantile(valid, [.025, .975]).tolist() if len(valid) else None)


def _evaluate(train, val, anchors, queries, seed, output):
    def blocked(note):
        return {key: semantics._blocked(note, len(queries)) for key in ('P22', 'P23')}

    if len({r[0] for r in anchors}) < 2 or len(queries) < 2:
        return blocked('Too few training groups or English translation queries.')
    readings = _readings(train, val, queries, seed)
    hidden = sum(text.count('?') for text in readings['damaged'])
    if not hidden:
        return blocked('No eligible gaps in aligned sequences.')
    routes = _routes(train, anchors, seed)
    scores = _predict(anchors, readings, seed, controls=True)
    scores['routed'] = np.column_stack([scores[r['choice']][:, i] for i, r in enumerate(routes.values())])
    truth, train_labels = _targets(queries), _targets(anchors)
    details = {}
    for i, topic in enumerate(TOPICS):
        y = truth[:, i]
        if y.all() or not y.any():
            continue
        auc = {name: float(roc_auc_score(y, pred[:, i])) for name, pred in scores.items()}
        details[topic] = dict(train_positives=int(train_labels[:, i].sum()), positives=int(y.sum()), auc=auc)
    if not details:
        return blocked('No varying validation cue labels.')
    methods = {k: float(np.mean([d['auc'][k] for d in details.values()])) for k in scores}
    with (output/'cue-scores.csv').open('x', encoding='utf8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['group', 'record', 'topic', 'present', *scores])
        for i, (g, identity, _, _) in enumerate(queries):
            for j, topic in enumerate(TOPICS):
                writer.writerow([g, identity, topic, int(truth[i, j]), *(p[i, j] for p in scores.values())])

    def result(value, baseline, names, note):
        cues = {t: d | dict(auc={k: d['auc'][k] for k in names}) for t, d in details.items()}
        return dict(status='COMPLETE', metric='cue_macro_auc', value=methods[value], baseline=methods[baseline],
                    paired_group_delta=_interval(queries, truth, scores[value], scores[baseline], seed),
                    n=len(queries), train=len(anchors), hidden_letters=hidden, methods={k: methods[k] for k in names},
                    cues=cues, note=note)

    p22 = result(MIX, 'sequence', ('clean', 'damaged', *REPAIRS, 'pool3', 'pool4', MIX, 'shuffled_mix'),
                 '75% neighbour reconstruction and 25% gapped cue scores vs reconstruction alone. Intact is reference only. '
                 'Previously explored on these queries. English cue ranking does not establish translation accuracy.')
    if any(routes[t]['folds'] >= 3 for t in details):
        p23 = result('routed', MIX, (MIX, 'specialists', 'routed', 'shuffled_mix', 'shuffled_specialists'),
                     'Per-topic logistic specialists vs retrieval, both using the 75/25 mix. Select specialists only '
                     'when ahead on training pairs across at least three usable folds. Ties and sparse cues use retrieval.')
    else:
        p23 = semantics._blocked('No varying topic has three usable training folds.', len(queries))
    return dict(P22=p22, P23=p23 | dict(routes=routes))


def run(train, val, snapshot, seed, output):
    if any(r['split'] != split for split, bank in [('train', train), ('validation', val)] for r in bank):
        raise ValueError('Expected development groups only')
    groups = [r['group'] for r in train + val]
    ids = [identity for r in train + val for identity in r['ids']]
    if len(set(groups)) != len(groups) or len(set(ids)) != len(ids):
        raise ValueError('Repeated group or inscription')
    with ZipFile(snapshot) as archive:
        paths = {Path(path).stem: path for path in isicily._verified(archive)}
        anchors = semantics._read(train, archive, paths)[1]['en']
        queries = semantics._read(val, archive, paths)[1]['en']
    result = _evaluate(train, val, anchors, queries, seed, output)
    return {phase: semantics._tracked(record, anchors, queries) for phase, record in result.items()}
