"""P59 and P60. Test ordered sign recovery and positional tendencies on new parents."""
from collections import Counter, defaultdict

import numpy as np

from ..pg_discovery_research import order
from ..pg_extended_research.common import json_write


DRAWS = 19
RESAMPLES = 999
METHODS = ('context', 'shuffled', 'slot_shuffle', 'position_length', 'frequency')
ROLES = ('initial', 'interior', 'final')


def _paired(groups, scores, primary, labels=None):
    groups, group = np.unique(groups, return_inverse=True)
    controls = [m for m in scores if m != primary]
    labels = np.zeros(len(group), dtype=int) if labels is None else np.unique(labels, return_inverse=True)[1]
    classes = int(labels.max()) + 1
    cells = group.ravel() * classes + labels.ravel()

    def totals(values):
        return np.bincount(cells, weights=values, minlength=len(groups)*classes).reshape(len(groups), classes)

    counts = totals(None)
    gains = np.stack([totals(scores[primary] - scores[m]) for m in controls], axis=2)
    observed = (gains.sum(0) / counts.sum(0)[:, None]).mean(0)
    rng = np.random.default_rng(5903)
    draws = []
    if len(groups) > 1:
        for start in range(0, RESAMPLES, 32):
            picks = rng.integers(len(groups), size=(min(32, RESAMPLES-start), len(groups)))
            support = counts[picks].sum(1)
            keep = (support > 0).all(1)
            draws.append((gains[picks[keep]].sum(1) / support[keep, :, None]).mean(1))
    valid = sum(len(d) for d in draws)
    ci = np.quantile(np.concatenate(draws), [.025, .975], axis=0).T if valid else [None] * len(controls)
    return {m: dict(gain=float(observed[i]), parents=len(groups), resamples=valid,
                    interval95=ci[i].tolist() if valid else None) for i, m in enumerate(controls)}


def _windows(rows):
    return [(r['group'], len(s), i, tuple(s[i:i+4])) for r in rows for s in r['sequences']
            for i in range(0, len(s)-3, 4)]


def _masks(window):
    for slot in range(4):
        yield slot, window[:slot] + window[slot+1:]


def _excluded(training, held):
    formulas = {w for _, _, _, w in held}
    masks = {mask for w in formulas for mask in _masks(w)}
    exact, near = set(), set()
    for group, _, _, w in training:
        if w in formulas:
            exact.add(group)
        elif any(mask in masks for mask in _masks(w)):
            near.add(group)
    return exact, exact | near


def _shuffle(windows, method, rng):
    return rng.permuted(windows, axis=1 if method == 'shuffled' else 0)


def _credit(scores, targets):
    if isinstance(scores, np.ndarray):
        answer = scores[np.arange(len(targets)), targets][:, None]
        better = (scores > answer + 1e-12).sum(1)
        ties = (abs(scores - answer) <= 1e-12).sum(1)
    else:
        import torch
        index = torch.as_tensor(targets, device=scores.device).clamp_min(0)
        answer = scores.gather(1, index[:, None])
        better = (scores > answer + 1e-12).sum(1).cpu().numpy()
        ties = ((scores - answer).abs() <= 1e-12).sum(1).cpu().numpy()
    return np.clip((np.array([[1], [3]]) - better) / ties, 0., 1.) * (targets >= 0)


def _device(values, device):
    if str(device) == 'cpu':
        return values
    import torch
    return torch.as_tensor(values, device=device)


def _context(windows, prior, query, device):
    n = len(prior)
    edges = (windows[:, :-1] * n + windows[:, 1:]).ravel()
    counts = np.bincount(edges, minlength=n*n).reshape(n, n)
    prior = _device(prior, device)

    def conditional(matrix):
        x = _device(np.vstack((matrix, np.zeros(n))), device)
        return (x + prior) / (x.sum(1)[:, None] + 1.)

    forward, backward = conditional(counts), conditional(counts.T)
    out = []
    for start in range(0, len(query), 2048):
        left, right, truth = query[start:start+2048].T
        scores = forward[_device(left, device)] * backward[_device(right, device)] / prior
        out.append(_credit(scores, truth))
    return np.concatenate(out, axis=1)


def _locations(windows):
    return np.array([min(length, 16)*8 + (4*(i+j)//length)*2 + j-1
                     for _, length, i, _ in windows for j in (1, 2)])


def _position(windows, train, held, query, prior, device):
    n = len(prior)
    keys = _locations(train) * n + windows[:, 1:3].ravel()
    table = np.bincount(keys, minlength=17*8*n).reshape(-1, n).astype(float)
    table[table.sum(1) == 0] = prior
    table = _device(table, device)
    keys = _locations(held)
    return np.concatenate([_credit(table[_device(keys[i:i+2048], device)], query[i:i+2048, 2])
                           for i in range(0, len(keys), 2048)], axis=1)


def _subsets(training, held):
    formulas = {w for _, _, _, w in training}
    triples = {w[i:i+3] for w in formulas for i in (0, 1)}
    frequency = Counter(t for _, _, _, w in training for t in w)
    mode = max(frequency.values(), default=0)
    return {
        'unseen_formula': np.repeat([w not in formulas for _, _, _, w in held], 2),
        'unseen_triple': np.array([w[i:i+3] not in triples for _, _, _, w in held for i in (0, 1)]),
        'non_dominant': np.array([frequency[t] < mode for _, _, _, w in held for t in w[1:3]]),
        'rare': np.array([1 <= frequency[t] <= 5 for _, _, _, w in held for t in w[1:3]])
    }


def _slices(key, cases, scores, subsets, audit):
    rows = []
    groups = np.array([c[0] for c in cases])
    audit['subsets'] = {}
    for name, mask in {'all': np.ones(len(cases), dtype=bool), **subsets}.items():
        subset = [cases[i] for i in np.flatnonzero(mask)]
        digest = order.fingerprint(map(repr, subset))
        values = {m: credit[0, mask] for m, credit in scores.items()}
        entry = dict(n=len(subset), eval_sha256=digest)
        audit['subsets'][name] = entry
        if subset:
            entry['paired_top1'] = _paired(groups[mask], values, 'context')
        if name != 'all':
            for m, credit in values.items():
                row = dict(key, method=m, metric=name+'_top1', n=len(subset), eval_sha256=digest)
                if subset:
                    row.update(value=float(credit.mean()))
                else:
                    row.update(status='BLOCKED_DATA', value=None, reason='No validation queries in this subset')
                rows.append(row)
    return rows


def _encode(training, cases):
    ids = order._inventory(w for _, _, _, w in training)
    if not 2 <= len(ids) <= order.MAX_TYPES:
        return None
    windows = np.array([[ids[t] for t in w] for _, _, _, w in training])
    query = np.array([[ids.get(t, -1) for t in c[-3:]] for c in cases])
    return windows, query, np.bincount(windows.ravel()) / windows.size


def _size_control(train, excluded, cases, device):
    parents, strata = defaultdict(list), defaultdict(list)
    for item in _windows(train):
        parents[item[0]].append(item)
    for parent, windows in parents.items():
        strata[len(windows)].append(parent)
    samples = [(pool, sum(p not in excluded for p in pool)) for pool in strata.values()]
    rng = np.random.default_rng(5905)
    values = []
    for _ in range(DRAWS):
        chosen = {pool[i] for pool, n in samples for i in rng.choice(len(pool), size=n, replace=False)}
        windows = [w for p in parents if p in chosen for w in parents[p]]
        fit = _encode(windows, cases)
        if fit is not None:
            retained, query, prior = fit
            values.append(float(_context(retained, prior, query, device)[0].mean()))
    return dict(seed=5905, parents=sum(n for _, n in samples), windows=len(windows), top1_draws=values,
                invalid_draws=DRAWS-len(values), mean_top1=float(np.mean(values)) if values else None)


def _panel(name, train, val, device, stage, excluded, full_windows, held, cases, synthetic=False):
    retained = [r for r in train if r['group'] not in excluded]
    key = order._key(name, retained, cases)
    path = stage / (name + '.json')
    audit = dict(key, train=order._coverage(retained), validation=order._coverage(val), synthetic=synthetic,
                 excluded_full_parents=sorted(excluded), removed_train_parents=len(train)-len(retained))
    training = _windows(retained)
    fit = _encode(training, cases)
    if not cases or fit is None:
        reason = f'After exclusions need complete windows in each split and 2–{order.MAX_TYPES} training types'
        json_write(path, dict(audit, reason=reason))
        return order._blocked(key, METHODS, reason)
    if audit['removed_train_parents']:
        audit['size_control'] = _size_control(train, excluded, cases, device)
    windows, query, prior = fit
    n = len(prior)
    frequency = _credit(np.broadcast_to(prior, (n, n)), np.arange(n))
    audit.update(train_types=n, unseen_targets=int((query[:, 2] < 0).sum()), modal_train_share=float(prior.max()))
    scores = {'context': _context(windows, prior, query, device),
              'position_length': _position(windows, training, held, query, prior, device),
              'frequency': frequency[:, query[:, 2]] * (query[:, 2] >= 0)}
    for seed, method in [(5101, 'shuffled'), (5902, 'slot_shuffle')]:
        rng = np.random.default_rng(seed)
        draws = [_context(_shuffle(windows, method, rng), prior, query, device) for _ in range(DRAWS)]
        scores[method] = np.mean(draws, axis=0)
        audit[method] = dict(seed=seed, top1_draws=[float(draw[0].mean()) for draw in draws])
    rows = order._score(key, cases, scores, audit)
    reference = [w for w in full_windows if w[0] not in excluded]
    rows.extend(_slices(key, cases, scores, _subsets(reference, held), audit))
    json_write(path, audit)
    return rows


def _machine(train, val, full_training):
    rng = np.random.default_rng(5904)

    def generate(rows):
        generated = []
        for i, row in enumerate(rows):
            a, b = rng.integers(11, size=2)
            signs = [f'A{a}', f'X{(a+3)%11}', f'B{b}', f'Y{(b+5)%11}']
            generated.append(dict(group=f"machine-{row['split']}-{i}", sequences=[signs], tokens=signs,
                                  ordered=True, split=row['split']))
        return generated

    full = generate(full_training)
    chosen = {r['group'] for r in train}
    selected = [sample for r, sample in zip(full_training, full) if r['group'] in chosen]
    return selected, generate(val), full


def p59(name, train, val, device, stage, full_training):
    order._check(name, train, val)
    order._check(name, full_training, val)
    full, held, cases = _windows(full_training), _windows(val), order._cases(val, True)
    exact, near = _excluded(full, held)
    rows = []
    for suffix, excluded in [('robust', set()), ('exact', exact), ('guarded', near)]:
        rows.extend(_panel(name+'-'+suffix, train, val, device, stage, excluded, full, held, cases))
    if name == 'sicily-greek':
        sample, test, population = _machine(train, val, full_training)
        rows.extend(_panel('synthetic-checksum-robust', sample, test, device, stage, set(), _windows(population),
                           _windows(test), order._cases(test, True), synthetic=True))
    return rows


def _roles(rows):
    return [(r['group'], j, i, len(s), t, 0 if i == 0 else 2 if i == len(s)-1 else 1)
            for r in rows for j, s in enumerate(r['sequences']) if len(s) >= 2 for i, t in enumerate(s)]


def _length_prior(cases):
    edge = 1. / np.array([c[3] for c in cases])
    return np.column_stack((edge, 1. - 2*edge, edge))


def _profile(tokens, roles, lengths, n):
    observed = np.bincount(tokens*3 + roles, minlength=n*3).reshape(n, 3)
    expected = np.column_stack([np.bincount(tokens, weights=v, minlength=n) for v in lengths.T])
    return observed, expected, (observed+1) / (expected+1)


def _role_results(key, cases, scores, audit):
    groups = [c[0] for c in cases]
    labels = np.array([c[5] for c in cases])
    parents, index = np.unique(groups, return_inverse=True)
    audit.update(query_groups=parents.tolist(), scores={}, paired_balanced_accuracy=_paired(groups, scores, 'role_profile', labels))
    rows = []
    for method, first in scores.items():
        by_group = np.bincount(index.ravel(), weights=first) / np.bincount(index.ravel())
        recalls = {ROLES[i]: float(first[labels == i].mean()) for i in np.unique(labels)}
        audit['scores'][method] = dict(recall=recalls, group_top1=by_group.tolist())
        for metric, value in [('balanced_accuracy', np.mean(list(recalls.values()))),
                              ('top1', first.mean()), ('equal_group_top1', by_group.mean())]:
            rows.append(dict(key, method=method, metric=metric, value=float(value)))
    return rows


def p60(name, train, val, device, stage, full_training):
    order._check(name, train, val)
    order._check(name, full_training, val)
    training, cases = _roles(train), _roles(val)
    ids = {t: i for i, t in enumerate(dict.fromkeys(c[4] for c in training))}
    key = order._key(name+'-roles', train, cases)
    path = stage / (name+'-roles.json')
    audit = dict(key, train=order._coverage(train), validation=order._coverage(val), positions=ROLES)
    if not cases or not 2 <= len(ids) <= order.MAX_TYPES:
        reason = f'Need runs with two or more signs in both splits and 2–{order.MAX_TYPES} training types'
        json_write(path, dict(audit, reason=reason))
        return [dict(r, metric='balanced_accuracy') for r in order._blocked(key, ['role_profile', 'length_only', 'shuffled'], reason)]
    tokens = np.array([ids[c[4]] for c in training])
    roles = np.array([c[5] for c in training])
    train_prior = _length_prior(training)
    runs = np.cumsum(roles == 0)
    observed, expected, profile = _profile(tokens, roles, train_prior, len(ids))
    parents = {(c[0], ids[c[4]]) for c in training}
    support = np.bincount([i for _, i in parents])
    audit['profiles'] = [dict(sign=t, parents=int(support[i]), counts=observed[i].tolist(),
                              expected=expected[i].tolist(), lift=profile[i].tolist()) for t, i in ids.items()]
    lookup = np.array([ids.get(c[4], -1) for c in cases])
    audit.update(unseen_signs=int((lookup < 0).sum()), validation_counts=dict(Counter(ROLES[c[5]] for c in cases)))
    query = _device(lookup, device)
    prior = _device(_length_prior(cases), device)
    target = np.array([c[5] for c in cases])

    def apply(lifts):
        table = _device(np.vstack((lifts, np.ones(3))), device)
        return _credit(prior * table[query], target)[0]

    scores = {'role_profile': apply(profile), 'length_only': _credit(prior, target)[0]}
    rng = np.random.default_rng(6001)
    controls = []
    for _ in range(DRAWS):
        scrambled = tokens[np.lexsort((rng.random(len(tokens)), runs))]
        controls.append(apply(_profile(scrambled, roles, train_prior, len(ids))[2]))
    scores['shuffled'] = np.mean(controls, axis=0)
    audit['shuffled'] = dict(seed=6001, top1_draws=[float(c.mean()) for c in controls])
    rows = _role_results(key, cases, scores, audit)
    json_write(path, audit)
    return rows
