"""Rank possible interpretations by the closest examples from distinct training artefacts."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from .interpretation_metrics import summarise

CONTEXT_FIELDS = ('date', 'location', 'material', 'route')
HIDE = {'period': {'date'}, 'location': {'location', 'route'}, 'route': {'location', 'route'}, 'material': {'material'}}
ARMS = ('frequency', 'image', 'metadata', 'image_metadata', 'image_metadata_companions')
NEIGHBOURS = 5


def visible_fields(target):
    return [field for field in CONTEXT_FIELDS if field not in HIDE.get(target, ())]


def context_values(record):
    result = {key: record[key] for key in CONTEXT_FIELDS if key in record}
    if 'midpoint' in record:
        half = record['width'] / 2
        result['date'] = (record['midpoint'] - half, record['midpoint'] + half)
    return result


def matches(field, a, b):
    if field == 'date':
        return a[0] <= b[1] and b[0] <= a[1]
    return a == b


def companion_images(rows, images):
    by_observation = defaultdict(list)
    vectors = np.zeros_like(images)
    for i, row in enumerate(rows):
        key = row['partition'], row['group'], row['observation_id'], row['revision_sha256']
        by_observation[key].append(i)
    for indices in by_observation.values():
        if len(indices) > 1:
            other = images[indices].astype(np.float64)
            other = other.sum(axis=0) - other
            vectors[indices] = other / np.linalg.norm(other, axis=1, keepdims=True)
    return vectors


def similarities(index, refs, images, companions, contexts, fields):
    visual = np.clip(images[refs] @ images[index], 0, 1)
    observed = {key: contexts[index][key] for key in fields if key in contexts[index]}
    metadata = np.zeros(len(refs))
    if observed:
        for j, ref in enumerate(refs):
            other = contexts[ref]
            metadata[j] = sum(key in other and matches(key, value, other[key]) for key, value in observed.items()) / len(observed)
    joint = visual + metadata
    channels = 1 + int(bool(observed))
    extra = int(bool(companions[index].any()))
    neighbours = np.clip(companions[refs] @ companions[index], 0, 1) if extra else 0
    return {'image': visual, 'metadata': metadata, 'image_metadata': joint / channels,
            'image_metadata_companions': (joint + neighbours) / (channels + extra)}


def group_votes(groups, scores):
    if scores is None:
        for group, indices in groups.items():
            yield group, 1.0, indices
        return
    best = []
    for group, indices in groups.items():
        peak = max(scores[j] for j in indices)
        if peak > 0:
            best.append((round(float(peak), 7), group, indices))
    best.sort(key=lambda entry: (-entry[0], entry[1]))
    cutoff = best[min(NEIGHBOURS, len(best)) - 1][0] if best else 0
    for score, group, indices in best:
        if score < cutoff or score <= 0:
            break
        yield group, score, [j for j in indices if round(float(scores[j]), 7) == score]


def rank(groups, labels, ids, scores):
    weights, support = Counter(), Counter()
    evidence = defaultdict(list)
    for group, strength, indices in group_votes(groups, scores):
        examples = {}
        for j in indices:
            examples.setdefault(labels[j], ids[j])
        for value, identity in examples.items():
            weights[value] += strength / len(examples)
            support[value] += 1
            if len(evidence[value]) < 3:
                evidence[value].append(dict(id=identity, group=group, similarity=strength))
    total = weights.total()
    candidates = [dict(value=value, score=round(weight / total, 10), groups=support[value], references=evidence[value])
                  for value, weight in weights.items()]
    candidates.sort(key=lambda item: (-item['score'], item['value']))
    if len(candidates) > 3:
        candidates = [item for item in candidates if item['score'] >= candidates[2]['score']]
    unique = len(candidates) == 1 or (len(candidates) > 1 and candidates[0]['score'] > candidates[1]['score'])
    decision = 'suggest' if unique and candidates[0]['groups'] >= 2 else 'abstain'
    return dict(candidates=candidates, decision=decision)


def evaluate(target, answers, rows, images, companions, contexts, stream):
    fields = visible_fields(target)
    refs = np.array([i for i, r in enumerate(rows) if r['partition'] == 'train' and r['id'] in answers], dtype=int)
    queries = [i for i, r in enumerate(rows) if r['partition'] == 'validation']
    ids = [rows[i]['id'] for i in refs]
    labels = [answers[identity] for identity in ids]
    vocabulary = set(labels)
    groups, uses = defaultdict(list), defaultdict(set)
    for j, i in enumerate(refs):
        groups[rows[i]['group']].append(j)
        uses[rows[i]['label']].add(labels[j])
    reviewed = sum(rows[i]['id'] in answers for i in queries)
    report = dict(target=target, visible_context=fields, training_rows=len(ids), training_classes=len(vocabulary),
                  training_artefacts=len(groups), validation_rows=len(queries), reviewed_validation=reviewed,
                  validation_with_context=sum(any(k in contexts[i] for k in fields) for i in queries),
                  validation_with_companions=sum(int(companions[i].any()) for i in queries))
    if len(vocabulary) < 2 or len(groups) < 2:
        return dict(report, status='BLOCKED_DATA', reason='Need two reviewed training values and two training artefacts.')
    prior = rank(groups, labels, ids, None)
    details = {name: [] for name in ARMS}
    for i in queries:
        row = rows[i]
        scores = similarities(i, refs, images, companions, contexts, fields)
        results = {'frequency': prior, **{name: rank(groups, labels, ids, score) for name, score in scores.items()}}
        truth = answers.get(row['id'])
        query = dict(id=row['id'], group=row['group'], truth=truth, supported=truth in vocabulary,
                     ambiguous_symbol=len(uses[row['label']]) > 1)
        for name, result in results.items():
            details[name].append({**query, **result})
        stream.write(json.dumps(dict(target=target, **query, models=results), ensure_ascii=False, allow_nan=False) + '\n')
    metrics = {name: summarise(items) for name, items in details.items()}
    return dict(report, status='SCORED' if reviewed else 'UNSCORED', models=metrics)
