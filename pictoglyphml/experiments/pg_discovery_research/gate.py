"""P56. Calibrate a shared or query-specific weight for each source of evidence."""
from collections import Counter
from dataclasses import dataclass
from html import escape
from itertools import combinations
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

import numpy as np

from ..pg_context_learning import roles
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_symbol_research import appearance, language

CLUES = ('image', 'neighbours', 'period', 'locality', 'material')
TEXT = ('form', 'context')
STEPS = 80


@dataclass
class Votes:
    classes: list
    prior: object
    values: object

    def features(self):
        import torch
        top, ids = self.values.topk(2, dim=2)
        gap = top[:, :, 0] - top[:, :, 1]
        agreements = [(ids[:, i, 0] == ids[:, j, 0]) & (gap[:, i] > 0) & (gap[:, j] > 0)
                      for i, j in combinations(range(gap.shape[1]), 2)]
        return torch.cat((gap.log1p(), (self.values.amax(2) - self.values.amin(2)).log1p(),
                          torch.stack(agreements, 1).float()), 1)


def _folds(groups):
    ordered = sorted(set(groups), key=lambda g: fingerprint(['P56', g]))
    for i in range(min(3, len(ordered))):
        yield set(ordered[i::3])


def _gate(x, parameters):
    return 2 * (parameters[0] + x @ parameters[1:]).sigmoid()


def _learn(folds, final, clues, *, balanced=False):
    import torch
    from torch.nn.functional import cross_entropy

    support, batches, counts = [], [], Counter()
    for groups, panel, truth in folds:
        lookup = {key: i for i, key in enumerate(panel.classes)}
        valid = [i for i, t in enumerate(truth) if t in lookup]
        support.append(dict(calibration_groups=sorted(groups), total=len(truth), supported=len(valid)))
        if valid:
            labels = [truth[i] for i in valid]
            counts.update(labels)
            batches.append((panel.features()[valid], panel.prior[valid], panel.values[valid], labels,
                            [lookup[t] for t in labels]))
    if len(batches) < 2 or len(counts) < 2:
        return None
    device = final.values.device
    all_features = torch.cat([b[0] for b in batches])
    centre = all_features.mean(0)
    scale = all_features.std(0, unbiased=False).clamp_min(.1)

    def transform(x):
        return ((x - centre) / scale).clamp(-4, 4)

    training = []
    for features, prior, values, labels, targets in batches:
        weight = [1 / counts[t] if balanced else 1. for t in labels]
        training.append((transform(features), prior, values, torch.tensor(targets, device=device),
                         torch.tensor(weight, device=device)))
    normalizer = sum(batch[-1].sum() for batch in training)
    fit = dict(clues=clues, folds=support, centre=centre.tolist(), scale=scale.tolist(), steps=STEPS,
               calibration_counts=dict(counts), balanced=balanced)
    scores, multipliers = {}, {}
    for name in ('static', 'adaptive'):
        size = 1 if name == 'static' else 1 + len(centre)
        params = torch.zeros((size, len(clues)), device=device, requires_grad=True)
        optimizer = torch.optim.Adam([params], lr=.05)
        for _ in range(STEPS):
            optimizer.zero_grad(set_to_none=True)
            loss = .002 * params.square().sum()
            for x, prior, votes, targets, weights in training:
                factors = _gate(x[:, :size-1], params)
                z = prior + (factors[:, :, None] * votes).sum(1)
                loss = loss + (cross_entropy(z, targets, reduction='none') * weights).sum() / normalizer
            loss.backward()
            optimizer.step()
        if not torch.isfinite(params).all():
            raise ValueError('Non-finite calibration coefficients')
        fit[name] = params.detach().tolist()
        factors = _gate(transform(final.features())[:, :size-1], params.detach())
        multipliers[name] = factors.cpu().numpy()
        scores[name] = final.prior + (factors[:, :, None] * final.values).sum(1)
    return scores, multipliers, fit


def _subset(rows, panel, mask):
    idx = np.flatnonzero(mask)
    groups, reindexed = np.unique(panel.groups[idx], return_inverse=True)
    selected = appearance.image.Panel([panel.keys[i] for i in idx], reindexed, [panel.letters[i] for i in idx],
                                      panel.images[idx], [panel.adjacent[i] for i in idx])
    return [rows[i] for i in groups], selected


def _visual(train, query, sample, held, device):
    import torch
    classes, y = appearance._labels(sample)
    visual = appearance._visual(sample, held, y, device)
    prior, local, history, _ = appearance._votes(sample, held, train, query, y, device)
    votes = torch.cat((visual[:, None], local[:, None], history), dim=1)
    return Votes(classes, prior.expand_as(visual), votes)


def _visual_folds(train, sample, device):
    groups = [train[g]['group'] for g in sample.groups]
    for fold in _folds(groups):
        selected = np.array([g in fold for g in groups])
        rows, inner = _subset(train, sample, ~selected)
        if len(set(inner.letters)) < 2:
            continue
        query, test = _subset(train, sample, selected)
        yield fold, _visual(rows, query, inner, test, device), test.letters


def _blocked(dataset, metric, n, n_train, digest):
    return [dict(dataset=dataset, metric=metric, method='adaptive', status='BLOCKED_DATA', n=n,
                 train_n=n_train, eval_sha256=digest, value=None, reason='Insufficient group-held calibration support')]


def _examples(stage, records, classes, cues, weights, contributions, adaptive, fixed, truth):
    delta = adaptive - fixed
    html = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>P56 · Greek readings</title><style>
body{font:16px/1.5 system-ui;color:#173730;background:#f5f5ef;margin:auto;max-width:58rem;padding:1rem}
article{padding:1rem;background:white;border-radius:12px;overflow:auto;margin:1rem 0}
table{border-collapse:collapse;width:100%}th,td{padding:.32rem;border-bottom:1px solid #dbe4db;text-align:right}
th:first-child{text-align:left}h1,h2{font-family:Georgia,serif;font-weight:normal}
</style><main><h1>What changed the Greek reading?</h1>
<p>Each masked, rendered letter has its own multipliers. A multiplier of 1 keeps the original vote.
The numbers in each candidate column include that multiplier. Higher scores favour the candidate.
A zero vote means neutral evidence. Scores are uncalibrated. Ties split credit. Examples show the first
three cases per outcome in saved order, ranked by adaptive score.</p>''']
    for title, mask in [('More credit', delta > 0), ('Less credit', delta < 0), ('Same credit', delta == 0)]:
        html.append(f'<h2>{title} · {int(mask.sum()):,}</h2>')
        for i in np.flatnonzero(mask)[:3]:
            symbols = [escape(classes[j]) for j in cues[i]]
            left, right = records.adjacent[i]
            html.append(f'<article>{escape(records.keys[i])} · {escape(left)} _ {escape(right)} · '
                        f'expected {escape(truth[i])} · fixed {fixed[i]:.2f} → adaptive {adaptive[i]:.2f}'
                        '<table><thead><tr><th>Signal</th><th>Weight</th>' + ''.join(f'<th>{s}</th>' for s in symbols)
                        + '</tr></thead><tbody>')
            for name, weight, values in zip(('Prior', *CLUES, 'Total'), (1, *weights[i], None), contributions[i], strict=True):
                shown = '—' if weight is None else f'{weight:.3f}'
                html.append(f'<tr><th>{name}</th><td>{shown}</td>' + ''.join(f'<td>{v:+.3f}</td>' for v in values) + '</tr>')
            html.append('</tbody></table></article>')
    html.append('</main></html>')
    (stage / 'gate-examples.html').write_text(''.join(html), encoding='utf-8')


def _images(train, val, sample, held, device, stage):
    import torch
    appearance.image._guard(train, val)
    dataset = 'sicily-greek-gate'
    model = _visual(train, val, sample, held, device)
    learned = _learn(_visual_folds(train, sample, device), model, CLUES)
    if learned is None:
        return _blocked(dataset, 'top1', len(held.keys), len(sample.keys), held.digest(val)[1])
    methods, weights, fit = learned
    json_write(stage / 'gate-fit.json', fit)
    base = model.values[:, 0] + model.prior + model.values[:, 1]
    methods['image_neighbours'] = base
    methods['combined'] = base + model.values[:, 2:].sum(1)
    rank = methods['adaptive'].argsort(dim=1, descending=True, stable=True)[:, :3]
    factors = torch.as_tensor(weights['adaptive'], device=device)
    votes = torch.cat((model.prior[:, None], factors[:, :, None] * model.values, methods['adaptive'][:, None]), 1)
    contributions = votes.gather(2, rank[:, None].expand(-1, votes.shape[1], -1)).cpu().numpy()
    evidence = dict(contributions=contributions, adaptive_weights=weights['adaptive'], static_weights=weights['static'])
    rows = appearance._score(stage, dataset, train, val, sample, held, model.classes, methods, evidence)
    _examples(stage, held, model.classes, evidence['adaptive'], weights['adaptive'], contributions,
              evidence['adaptive_credit'], evidence['combined_credit'], held.letters)
    return rows


def _text(train, held, device, *, controls=False):
    import torch
    classes = sorted({r['label'] for r in train})
    y = np.array([classes.index(r['label']) for r in train])
    vectors = {name: language._features(train, held, name) for name in TEXT}
    if controls:
        vectors['combined'] = [np.hstack(pair) for pair in zip(vectors['context'], vectors['form'], strict=True)]
    scores, seen = {}, {}
    for name, pair in vectors.items():
        seen[name] = pair[1].any(axis=1)
        raw = roles._classify(pair, y, device)
        raw[~seen[name]] = 0
        scores[name] = torch.as_tensor(raw, device=device)
    model = Votes(classes, torch.zeros_like(scores['form']), torch.stack([scores[k] for k in TEXT], dim=1))
    return model, scores, seen


def _text_folds(train, device):
    for fold in _folds([r['group'] for r in train]):
        base = [r for r in train if r['group'] not in fold]
        queries = [r for r in train if r['group'] in fold]
        if len({r['label'] for r in base}) < 2:
            continue
        yield fold, _text(base, queries, device)[0], [r['label'] for r in queries]


def _categories(train, held, device, stage):
    dataset = 'sicily-greek-category-gate'
    digest = roles._digest(held)

    def blocked():
        return _blocked(dataset, 'balanced_accuracy', len(held), len(train), digest)

    if not held or len({r['label'] for r in train}) < 2:
        return blocked()
    if {r['group'] for r in train} & {r['group'] for r in held}:
        raise ValueError('Overlapping category groups')
    model, methods, seen = _text(train, held, device, controls=True)
    learned = _learn(_text_folds(train, device), model, TEXT, balanced=True)
    if learned is None:
        return blocked()
    extra, weights, fit = learned
    json_write(stage / 'category-gate-fit.json', fit)
    methods.update(extra)
    truth = Counter(r['label'] for r in held)
    records = [dict(**r, weights=dict(zip(TEXT, w.tolist(), strict=True)), decisions={})
               for r, w in zip(held, weights['adaptive'], strict=True)]
    rows = []
    for name, scores in methods.items():
        credit = Counter()
        supported = seen.get(name, seen['combined'])
        for row, ok, z in zip(records, supported, scores.cpu().numpy(), strict=True):
            winners = [model.classes[i] for i in np.flatnonzero(z == z.max())] if ok else []
            c = 1 / len(winners) if row['label'] in winners else 0.
            row['decisions'][name] = dict(winners=winners, top1=c)
            credit[row['label']] += c
        balanced = fmean(credit[k] / n for k, n in truth.items())
        for metric, value in [('balanced_accuracy', balanced), ('top1', sum(credit.values()) / len(held))]:
            rows.append(dict(dataset=dataset, metric=metric, method=name, value=value, n=len(held),
                             train_n=len(train), eval_sha256=digest, abstentions=int((~supported).sum())))
    roles._write(stage / 'category-gate.jsonl', records)
    return rows


def p56(data, arm, device, stage):
    train, held, sample, query = appearance._greek(data, arm)
    ids = [identity for r in train + held for identity in r['ids']]
    if len(ids) != len(set(ids)) or any(r['language'] != 'grc' or not r['ids'] for r in train + held):
        raise ValueError('Need distinct Greek editions')
    results = _images(train, held, sample, query, device, stage)
    with ZipFile(data['snapshot']) as archive:
        paths = {Path(p).stem: p for p in language.isicily._verified(archive)}
        left, right = [language._extract(rows, archive, paths, False)['categories'] for rows in (train, held)]
    return results + _categories(left, right, device, stage)
