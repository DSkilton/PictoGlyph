"""P46 and P50. Group by shape before looking at labels, then test cues for reading."""
from collections import Counter, defaultdict

import numpy as np

from ..pg_context_learning import attribution, multimodal as image, study
from ..pg_extended_research.common import json_write

SEED = 4617
BATCH = 4096


def _greek(data, arm):
    train, val = study.cohort(data, 'sicily-greek', arm)
    image._guard(train, val)
    return train, val, image._simulation(train, True), image._simulation(val, False)


def _pooled(panel, device):
    import torch
    from torch.nn.functional import avg_pool2d

    pixels = torch.as_tensor(panel.images, device=device)
    return torch.cat([avg_pool2d(x[:, None].float()/255, 2).flatten(1) for x in pixels.split(BATCH)])


def _labels(sample):
    alphabet = sorted(set(sample.letters))
    if len(alphabet) < 2:
        raise ValueError('Need at least two training letters')
    ids = {c: i for i, c in enumerate(alphabet)}
    return alphabet, np.array([ids[c] for c in sample.letters])


def _score(stage, dataset, train, val, sample, held, alphabet, methods, evidence):
    index = {c: i for i, c in enumerate(alphabet)}
    y = np.array([index.get(c, -1) for c in held.letters])
    known = y >= 0
    counts = np.bincount(held.groups)
    pixels, digest = held.digest(val)
    rows = []
    for method, scores in methods.items():
        z = scores.cpu().numpy()
        if z.shape != (len(y), len(index)) or not np.isfinite(z).all():
            raise ValueError('Invalid score matrix')
        target = z[np.arange(len(y)), y, None]
        higher = (z > target).sum(1)
        equal = (z == target).sum(1)
        first = known * (higher == 0) / equal
        by_group = np.bincount(held.groups, weights=first)
        metrics = dict(top1=first.mean(), top3=(known * np.clip((3-higher)/equal, 0, 1)).mean(),
                       equal_group_top1=np.mean(by_group[counts > 0]/counts[counts > 0]))
        rows.extend(dict(dataset=dataset, metric=k, method=method, value=float(v), n=len(y),
                         train_n=len(sample.keys), eval_sha256=digest) for k, v in metrics.items())
        evidence[method] = np.argsort(-z, axis=1, kind='stable')[:, :3].copy()
        evidence[method + '_credit'] = first
    np.savez_compressed(stage / (dataset+'.npz'), ids=held.keys, groups=held.groups, classes=alphabet,
                        truth=y, **evidence)
    json_write(stage / (dataset+'.json'), dict(train_groups=[r['group'] for r in train],
               eval_groups=[r['group'] for r in val], eval_sha256=digest, eval_pixels_sha256=pixels,
               n=len(y), supported=int(known.sum()), classes=alphabet, reserved_test_evaluated=False))
    return rows


def _assign(images, centres):
    import torch
    return torch.cat([(x @ centres.T).argmax(1) for x in images.split(BATCH)])


def _memberships(training, queries, k):
    import torch
    from torch.nn.functional import normalize

    def descriptor(x):
        return normalize(x - x.mean(1, keepdim=True))

    training, queries = descriptor(training), descriptor(queries)
    initial = np.random.default_rng(SEED).permutation(len(training))[:k]
    centres = training[initial]
    for _ in range(12):
        membership = _assign(training, centres)
        sums = torch.zeros_like(centres).index_add_(0, membership, training)
        centres = torch.where(sums.norm(dim=1, keepdim=True) > 0, normalize(sums), centres)
    membership = _assign(training, centres)
    occupied = torch.bincount(membership, minlength=len(centres)).nonzero().flatten()
    centres = centres[occupied]
    return _assign(training, centres).cpu().numpy(), _assign(queries, centres).cpu().numpy(), centres


def _clusters(train, val, sample, held, stage, device, dataset, k):
    import torch

    image._guard(train, val)
    members, queries, centres = _memberships(_pooled(sample, device), _pooled(held, device), k)
    classes, y = _labels(sample)
    rng = np.random.default_rng(SEED)
    shuffled = y.copy()
    for group in np.unique(sample.groups):
        mask = sample.groups == group
        shuffled[mask] = rng.permutation(y[mask])

    def votes(labels):
        hist = np.zeros((len(centres), len(classes)), dtype=np.int64)
        np.add.at(hist, (members, labels), 1)
        return torch.as_tensor(hist[queries], dtype=torch.float32)

    methods = dict(clusters=votes(y), shuffled_labels=votes(shuffled),
                   prior=torch.as_tensor(np.bincount(y)).float().expand(len(queries), -1))
    families = []
    for cluster in range(len(centres)):
        ids = np.flatnonzero(members == cluster)
        labels = Counter(sample.letters[i] for i in ids)
        families.append(dict(cluster=cluster, n=len(ids), groups=len(set(sample.groups[ids])),
                             labels=labels, examples=[sample.keys[i] for i in ids[:5]]))
    json_write(stage / (dataset+'-families.json'), families)
    evidence = dict(train_cluster=members, train_ids=sample.keys, cluster=queries, centres=centres.cpu().numpy())
    return _score(stage, dataset, train, val, sample, held, classes, methods, evidence)


def p46(data, arm, device, stage):
    rows = _clusters(*_greek(data, arm), stage, device, 'sicily-greek-clusters', 64)
    if 'hiragana' in data:
        train, val = study.cohort(data, 'hiragana', arm)
        photos = image._photographs(data['root'], train, val, arm)
        rows.extend(_clusters(train, val, *photos, stage, device, 'hiragana-clusters', 256))
    return rows


def _visual(sample, held, y, device):
    import torch

    x = _pooled(sample, device)
    labels = torch.as_tensor(y, device=device)
    counts = torch.bincount(labels).float()
    means = x.new_zeros(len(counts), x.shape[1]).index_add_(0, labels, x)/counts[:, None]
    residual = x - means[labels]
    covariance = residual.T @ residual / len(labels)
    covariance.diagonal().add_(.001)
    weights = torch.linalg.solve(covariance, means.T)
    return _pooled(held, device) @ weights - .5 * (means.T * weights).sum(0)


def _profile(row):
    interval = attribution._interval(row)
    period = None
    if interval:
        a, b = ((v - 1)//200 for v in interval)
        if a == b:
            period = a
    return period, row['region'].strip().casefold() or None, attribution._material(row) or None


def _votes(sample, held, train, val, y, device):
    import torch

    prior = np.bincount(y)/len(y)
    profiles = [_profile(g) for g in train]
    query = [_profile(g) for g in val]
    perm = np.random.default_rng(5017).permutation(len(train))
    shifted = np.empty_like(perm)
    shifted[perm] = np.roll(perm, 1)
    counts = defaultdict(lambda: np.zeros_like(prior))
    for i, g, (left, right) in zip(y, sample.groups, sample.adjacent, strict=True):
        for key in [('L', left), ('R', right), ('pair', left, right)]:
            counts[key][i] += 1
        for mode, group in [('real', g), ('shuffle', shifted[g])]:
            for j, value in enumerate(profiles[group]):
                if value is not None:
                    counts[mode, j, value][i] += 1

    def sequence(left, right):
        one = counts['L', left] + counts['R', right] + 5 * prior
        two = counts['pair', left, right] + 5 * one/one.sum()
        return np.log((two/two.sum())/prior)

    def history(mode):
        vote = np.zeros((len(query), 3, len(prior)), dtype=np.float32)
        for i, profile in enumerate(query):
            for j, value in enumerate(profile):
                key = mode, j, value
                if key in counts:
                    hist = counts[key] + 50 * prior
                    vote[i, j] = np.log((hist/hist.sum())/prior) / 3
        return torch.as_tensor(vote[held.groups], device=device)

    local = np.stack([sequence(*pair) for pair in held.adjacent])
    return (torch.as_tensor(np.log(prior), dtype=torch.float32, device=device),
            torch.as_tensor(local, dtype=torch.float32, device=device), history('real'), history('shuffle'))


def _recovery(train, val, sample, held, stage, device):
    image._guard(train, val)
    classes, y = _labels(sample)
    visual = _visual(sample, held, y, device)
    prior, local, catalogue, shuffle = _votes(sample, held, train, val, y, device)
    history = catalogue.sum(1)
    base = visual + prior
    combined = base + local + history
    methods = dict(prior=prior.expand_as(visual), image=base, neighbours=prior+local, history=prior+history,
                   image_history=base+history, neighbours_history=prior+local+history, image_neighbours=base+local,
                   shuffled_history=base+local+shuffle.sum(1), combined=combined)
    parts = dict(log_prior=methods['prior'], image_vote=visual, neighbour_vote=local)
    for i, field in enumerate(('period', 'locality', 'material')):
        parts[field+'_vote'] = catalogue[:, i]
        methods['without_'+field] = combined - catalogue[:, i]
    leaders = combined.argsort(dim=1, descending=True, stable=True)[:, :3]
    evidence = {name: z.gather(1, leaders).cpu().numpy() for name, z in parts.items()}
    evidence.update(adjacent=held.adjacent, total=combined.gather(1, leaders).cpu().numpy())
    return _score(stage, 'sicily-greek-recovery', train, val, sample, held, classes, methods, evidence)


def p50(data, arm, device, stage):
    return _recovery(*_greek(data, arm), stage, device)
