"""P32. Editorial span classification and word retrieval inside known passage pairs.

The classifiers never receive glosses or catalogue labels as features. Rosetta word
links train the two subword projections. Canopus links are provisional scoring keys.
"""

from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..pg_canopus_transfer import evaluate, model, sources
from ..pg_contextual_research import isicily
from ..pg_integrated_research import semantics
from ..pg_rosetta_research.align import ARMS, relative_distance

SEED = 931


def _digest(data):
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _write(path, records):
    with path.open('x', encoding='utf-8') as stream:
        for row in records:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def _slices(records, axis):
    """Diagnostic slices depend on the training sample, so keep them outside the paired metrics."""
    report = {}
    for method in sorted({r['method'] for r in records}):
        by_form = report[method] = {}
        for seen in (False, True):
            subset = [r for r in records if r['method'] == method and r[axis] == seen]
            stats = {'n': len(subset), 'abstentions': sum(not r['predictions'] for r in subset)}
            for metric in ('top1', 'top3'):
                if subset and metric in subset[0]:
                    stats[metric] = fmean(r[metric] for r in subset)
            by_form['seen' if seen else 'unseen'] = stats
    return report


def _blocked(info, reason):
    return {**info, 'method': 'subword', 'metric': 'top1', 'status': 'BLOCKED_DATA', 'value': None, 'reason': reason}


def _features(train, held):
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(1, 3), lowercase=False, max_features=4096,
                                 sublinear_tf=True, dtype=np.float32)
    return vectorizer.fit_transform(train).toarray(), vectorizer.transform(held).toarray()


def _editorial(train, val, snapshot):
    for rows, split in ((train, 'train'), (val, 'validation')):
        if any(r['split'] != split or not r['ids'] for r in rows):
            raise ValueError('P32 requires Greek development groups with edition IDs')
    groups = [r['group'] for r in train + val]
    ids = [key for r in train + val for key in r['ids']]
    if len(groups) != len(set(groups)) or len(ids) != len(set(ids)):
        raise ValueError('Shared group or inscription in P32')
    with ZipFile(snapshot) as archive:
        paths = {Path(p).stem: p for p in isicily._verified(archive)}
        return [semantics._read(rows, archive, paths)[0] for rows in (train, val)]


def _classify(features, y, device):
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    x, q = (torch.as_tensor(v, dtype=torch.float32, device=device) for v in features)
    target = torch.as_tensor(y, dtype=torch.long, device=device)
    counts = torch.bincount(target)
    net = nn.Sequential(nn.Linear(x.shape[1], 48), nn.GELU(), nn.Linear(48, len(counts))).to(device)
    loss = nn.CrossEntropyLoss(weight=counts.float().reciprocal())
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        loss(net(x), target).backward()
        opt.step()
    with torch.no_grad():
        logits = net(q)
        if not torch.isfinite(logits).all():
            raise ValueError('Non-finite P32 span scores')
        return logits.cpu().numpy()


def _roles(train, val, device, output):
    info = dict(dataset='sicily-greek-roles', train_n=len(train), n=len(val), eval_sha256=_digest(val))
    counts = Counter(label for _, _, label in train)
    held = Counter(label for _, _, label in val)
    classes = sorted(counts)
    labels = set(semantics.ROLES.values()) | {'object', 'action'}
    support = {k: dict(train=counts[k], validation=held[k], recall={}) for k in sorted(labels)}
    results = []
    for k, v in support.items():
        if not v['train'] or not v['validation']:
            reason = ('No verified editorial labels for this category' if k in {'object', 'action'}
                      else 'No annotated training or validation spans in this arm')
            v.update(status='BLOCKED_DATA', reason=reason)
        else:
            v.update(status='COMPLETE')
    unsupported = [k for k in ('object', 'action') if k not in counts and k not in held]
    for k in unsupported:
        results.append(_blocked(dict(info, dataset=f'sicily-greek-{k}', train_n=0, n=0, eval_sha256=_digest([])),
                                support[k]['reason']))
    details = []
    if len(classes) < 2 or not val:
        results.append(_blocked(info, 'Need two training classes and annotated Greek validation spans'))
    else:
        forms = [text for _, text, _ in train]
        known = set(forms)
        queries = [text for _, text, _ in val]
        y = np.array([classes.index(label) for _, _, label in train])
        lengths = [np.log1p([[len(text), len(text.split())] for text in rows]) for rows in (forms, queries)]
        features = _features(forms, queries)
        for name, data, labels_y in [('length', lengths, y), ('subword', features, y),
                                     ('shuffled', features, np.random.default_rng(SEED).permutation(y))]:
            scores = _classify(data, labels_y, device)
            credits = Counter()
            for (group, text, gold), x, logits in zip(val, data[1], scores, strict=True):
                winners = [classes[j] for j in np.flatnonzero(logits == logits.max())] if x.any() else []
                credit = 1 / len(winners) if gold in winners else 0.
                details.append(dict(group=group, text=text, label=gold, seen=text in known,
                                    method=name, predictions=winners, top1=credit))
                credits[gold] += credit
            for label in held:
                support[label]['recall'][name] = credits[label] / held[label]
            for metric, value in [('top1', sum(credits.values()) / len(val)),
                                  ('balanced_accuracy', fmean(credits[k] / held[k] for k in held))]:
                results.append(dict(info, method=name, metric=metric, value=value,
                                    unsupported=sum(held[k] for k in held.keys() - counts.keys())))
    support['by_exact_training_span'] = _slices(details, 'seen')
    _write(output / 'role-predictions.jsonl', details)
    _write(output / 'role-support.json', [support])
    return results


def _links(training, direction, sections):
    left, right = direction
    links = []
    for k in sections:
        words = [[model.normalise(training.forms[s][t], s) for t in training.texts[s][k]] for s in direction]
        for i, targets in sorted(training.gold.get((left, right, k), {}).items()):
            for j in sorted(targets):
                if not (0 <= i < len(words[0]) and 0 <= j < len(words[1])):
                    raise ValueError('Rosetta word link out of range')
                if words[0][i] and words[1][j]:
                    links.append((words[0][i], words[1][j]))
    return links


def _projections(links, queries, device, shuffle):
    """Contrastive training over distinct linked training forms. Negatives are other training words."""
    import torch
    from torch import nn
    from torch.nn.functional import log_softmax, normalize

    torch.manual_seed(SEED)
    encoded, net = [], nn.ModuleList()
    for forms, query in zip(zip(*links), queries, strict=True):
        index = {w: i for i, w in enumerate(sorted(set(forms)))}
        x, q = _features(list(index), query)
        encoded.append(([index[t] for t in forms], torch.as_tensor(x, device=device), torch.as_tensor(q, device=device)))
        net.append(nn.Linear(x.shape[1], 48, bias=False))
    net.to(device)
    (i, x, q), (j, y, r) = encoded
    if shuffle:
        j = np.random.default_rng(SEED).permutation(j)
    mass = np.zeros((len(x), len(y)), dtype=np.float32)
    np.add.at(mass, (i, j), 1)
    target = torch.as_tensor(mass / mass.sum(), device=device)

    def scores(a, b):
        return 8 * normalize(net[0](a)) @ normalize(net[1](b)).T

    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        logits = scores(x, y)
        loss = -0.5 * (target * (log_softmax(logits, dim=1) + log_softmax(logits, dim=0))).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        values = scores(q, r)
        if not torch.isfinite(values).all():
            raise ValueError('Non-finite P32 word scores')
        valid = q.any(dim=1)[:, None] & r.any(dim=1)[None, :]
        return values.cpu().numpy(), valid.cpu().numpy()


def _probes(clauses, spec, direction):
    index = {c.key: c for c in clauses}
    if len(index) != len(clauses):
        raise ValueError('Duplicate clause ID')
    seen, probes = set(), []
    for row in spec:
        c = index[row['id']]
        x, y = c.demotic, c.greek['kom']
        i, j = int(row['d_index']), int(row['g_offset'])
        if direction == 'GD':
            x, y, i, j = y, x, j, i
        if not (0 <= i < len(x) and 0 <= j < len(y)) or (c.key, i) in seen:
            raise ValueError('Duplicate or invalid Canopus query')
        seen.add((c.key, i))
        probes.append((x, y, i, j))
    return probes


def _credit(scores, valid, j):
    """No support means abstention. Never reward a masked-out candidate at the top-k boundary."""
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite ranking')
    allowed = np.flatnonzero(valid)
    leaders = []
    if len(allowed):
        best = scores[allowed].max()
        leaders = allowed[np.isclose(scores[allowed], best, rtol=0, atol=1e-12)].tolist()
    if not valid[j]:
        return leaders, 0., 0.
    rank = evaluate.rank(scores[allowed], int(valid[:j].sum()))
    return leaders, rank['top1'], rank['top3']


def _words(training, clauses, spec, direction, arm, device):
    frozen = model.fit(training, direction, arm, repeats=0)
    links = _links(training, direction, frozen.train)
    probes = _probes(clauses, spec, direction)
    stamp = _digest([direction, spec, probes])
    info = dict(dataset=f'canopus-words-{direction}', train_n=len(frozen.train), n=len(probes),
                eval_sha256=stamp, training_links=len(links))
    if not probes or any(len({link[i] for link in links}) < 2 for i in (0, 1)):
        return [_blocked(info, 'Insufficient distinct Rosetta links or Canopus probes')], []

    source_vocab, target_vocab = map(set, zip(*links))
    queries = [model.normalise(x[i], direction[0]) for x, _, i, _ in probes]
    candidates = [model.normalise(t, direction[1]) for _, y, _, _ in probes for t in y]
    neural, mask = _projections(links, (queries, candidates), device, False)
    shuffled, _ = _projections(links, (queries, candidates), device, True)
    details = []
    start = 0
    for k, (x, y, i, j) in enumerate(probes):
        a, b = frozen.model.encode(frozen.source.map(x), frozen.target.map(y))
        lexical = frozen.model.strength[a[i], b]
        linked = frozen.linked[a[i], b]
        pos = -5 * relative_distance(len(x), len(y))[i]
        span = slice(start, start + len(y))
        start += len(y)
        subword = neural[k, span]
        valid = mask[k, span]
        all_words = np.ones(len(y), dtype=bool)
        for method, scores, allowed in [
            ('position', pos, all_words),
            ('lexical', lexical, lexical > 1e-12),
            ('lexical_position', lexical + pos, all_words),
            ('linked', linked, linked > 1e-12),
            ('subword', subword, valid),
            ('subword_position', subword + pos, valid),
            ('shuffled', shuffled[k, span], valid)
        ]:
            leaders, top1, top3 = _credit(scores, allowed, j)
            details.append(dict(spec[k], direction=direction, method=method, query=x[i], expected=y[j],
                                query_seen_exact=x[i] in frozen.source.exact, answer_seen_exact=y[j] in frozen.target.exact,
                                query_linked_normalised=queries[k] in source_vocab,
                                answer_linked_normalised=candidates[span.start + j] in target_vocab,
                                predictions=[(p, y[p]) for p in leaders], abstain=not leaders,
                                supported=bool(allowed[j]), top1=top1, top3=top3))
    results = []
    for method in sorted({r['method'] for r in details}):
        subset = [r for r in details if r['method'] == method]
        for metric in ('top1', 'top3'):
            results.append(dict(info, method=method, metric=metric, value=fmean(r[metric] for r in subset),
                                abstentions=sum(r['abstain'] for r in subset)))
    return results, details


def run(training, clauses, greek_train, greek_val, arm, device, output, snapshot):
    if arm not in ARMS:
        raise ValueError('Unknown training arm')
    train, val = _editorial(greek_train, greek_val, snapshot)
    results = _roles(train, val, device, output)
    spec = sources.read_table('probes.csv')
    details = []
    slices = {}
    for direction in ('DG', 'GD'):
        metrics, rows = _words(training, clauses, spec, direction, arm, device)
        slices[direction] = {axis: _slices(rows, axis) for axis in ('query_seen_exact', 'answer_seen_exact',
                                                                    'query_linked_normalised', 'answer_linked_normalised')}
        results.extend(metrics)
        details.extend(rows)
    _write(output / 'word-probes.jsonl', details)
    _write(output / 'word-support.json', [slices])
    return results
