"""P47–P48. Recover editorial structure and broad categories from masked Greek context."""

from collections import Counter
from itertools import groupby
from pathlib import Path
from statistics import fmean
from unicodedata import category, name, normalize
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..pg_context_learning import roles, study
from ..pg_contextual_research import isicily
from ..pg_integrated_research import semantics
from ..pg_rosetta_research.align import ARMS

WINDOW = 8
STOP = (isicily.BREAK - semantics.ROLES.keys()) | isicily.SKIP | {'choice', 'expan', 'abbr', 'subst'}
BLOCKS = {'div', 'ab', 'l', 'lg'}


def _letters(text):
    for c in normalize('NFD', text.lower().replace('ς', 'σ')):
        if category(c).startswith('M'):
            continue
        if c.isalpha() and name(c, '').startswith('GREEK'):
            yield c
        elif not c.isspace():
            yield '|'


def _plain(text, words):
    if not text or not text.strip():
        return
    if words:
        yield None
        return
    for c in _letters(text):
        yield None if c == '|' else (c, '')


def _stream(node, words, person=False):
    if node.tag in STOP or node.get('cert') == 'low':
        yield None
        return
    if words and node.tag == 'w':
        simple = all((child is node or child.tag == 'hi') and child.get('cert') != 'low' for child in node.iter())
        value = ''.join(node.itertext()).strip()
        clean = ''.join(_letters(value))
        valid = simple and clean and '|' not in clean and len(value.split()) == 1
        yield (clean, '') if valid else None
        return
    if not words and node.tag in semantics.ROLES:
        spans = list(semantics._roles(node, person))
        if len(spans) == 1:
            value, label = spans[0]
            yield value.replace(' ', ''), label
        else:
            yield None
        return
    if node.tag in BLOCKS:
        yield None
    yield from _plain(node.text, words)
    for child in node:
        yield from _stream(child, words, person or node.tag == 'persName')
        yield from _plain(child.tail, words)
    if node.tag in BLOCKS:
        yield None


def _examples(node, words):
    for visible, items in groupby(_stream(node, words), key=lambda x: x is not None):
        if not visible:
            continue
        segment = list(items)
        text = ''.join(t for t, _ in segment)
        if words and len(segment) < 2:
            continue
        start = 0
        ends = set()
        for token, label in segment:
            stop = start + len(token)
            left, right = text[max(0, start - WINDOW):start], text[stop:stop + WINDOW]
            if words:
                ends.add(stop)
                if len(token) > 2 and token[-2:] in {'οσ', 'ον', 'ου'}:
                    yield 'endings', left, token[:-2], right, token[-2:]
            elif label:
                yield 'categories', left, token, right, label
            start = stop
        if words:
            for k in range(1, len(text)):
                yield 'boundaries', text[max(0, k - WINDOW):k], '', text[k:k + WINDOW], 'break' if k in ends else 'inside'


def _extract(rows, archive, paths, words):
    cases = {key: [] for key in (('boundaries', 'endings') if words else ('categories',))}
    for row in rows:
        for identity in sorted(row['ids']):
            root = ET.fromstring(archive.read(paths[identity]))
            for node in root.iter():
                node.tag = node.tag.rsplit('}', 1)[-1]
            editions = root.findall('.//div[@type="edition"][@subtype="primary"]')
            if len(editions) != 1 or any(e.get(isicily.LANG, 'grc') != 'grc' for e in editions[0].iter()) or editions[0].get(isicily.LANG) != 'grc':
                raise ValueError('Expected a single primary Greek edition')
            for index, (task, left, form, right, label) in enumerate(_examples(editions[0], words)):
                cases[task].append(dict(group=row['group'], edition=identity, index=index, left=left, form=form, right=right, label=label))
    return cases


def _features(train, held, field):
    def encode(r):
        if field == 'form':
            return r['form']
        return r['left'] + '|' + r['right'] if r['left'] or r['right'] else ''

    docs = [encode(r) for r in train]
    if not any(docs):
        return [np.zeros((len(items), 1), dtype=np.float32) for items in (train, held)]
    vec = TfidfVectorizer(analyzer='char', ngram_range=(1, 3), max_features=1024, lowercase=False, dtype=np.float32)
    return vec.fit_transform(docs).toarray(), vec.transform([encode(r) for r in held]).toarray()


def _methods(task, train, held, y):
    position = [np.array([[len(r['left']), len(r['right'])] for r in rows], dtype=np.float32) / WINDOW for rows in (train, held)]
    contexts = _features(train, held, 'context')
    yield 'position', position, y
    yield 'context', contexts, y
    yield 'shuffled', contexts, np.random.default_rng(4748).permutation(y)
    if task != 'boundaries':
        form = _features(train, held, 'form')
        yield 'form', form, y
        yield 'combined', [np.hstack(pair) for pair in zip(contexts, form, strict=True)], y


def _score(task, train, held, device, stage):
    info = dict(dataset=f'sicily-greek-{task}', n=len(held), train_n=len(train), eval_sha256=roles._digest(held))
    counts, truth = [Counter(r['label'] for r in rows) for rows in (train, held)]
    classes = sorted(counts)
    if len(classes) < 2 or not held:
        reason = 'Need at least two training categories and one validation example'
        return [dict(info, status='BLOCKED_DATA', metric='balanced_accuracy', method=method, value=None, reason=reason)
                for method in ('context', 'position')]
    y = np.array([classes.index(r['label']) for r in train])
    groups = Counter(r['group'] for r in held)
    largest = max(sorted(groups), key=groups.get)
    retained = [r for r in held if r['group'] != largest]
    reduced = dict(info, dataset=f'sicily-greek-{task}-omit-largest', n=len(retained),
                   eval_sha256=roles._digest(retained), omitted_group=largest)
    evidence = [dict(row, decisions={}) for row in held]
    results, by_class = [], {}
    for method, inputs, labels in _methods(task, train, held, y):
        logits = roles._classify(inputs, labels, device)
        credits, per_group = Counter(), Counter()
        unsupported = 0
        for record, features, scores in zip(evidence, inputs[1], logits, strict=True):
            winners = [classes[j] for j in np.flatnonzero(scores == scores.max())] if features.any() else []
            credit = 1 / len(winners) if record['label'] in winners else 0.
            unsupported += int(not winners)
            record['decisions'][method] = dict(winners=winners, top1=credit)
            credits[record['label']] += credit
            per_group[record['group']] += credit
        recall = {k: credits[k] / n for k, n in truth.items()}
        by_class[method] = recall
        weighted = fmean(per_group[g] / n for g, n in groups.items())
        for metric, value in [('top1', sum(credits.values()) / len(held)), ('balanced_accuracy', fmean(recall.values())),
                              ('equal_group_top1', weighted)]:
            results.append(dict(info, metric=metric, method=method, value=value, abstentions=unsupported))
        if retained:
            by_label = Counter(r['label'] for r in retained)
            credit = Counter()
            for row in evidence:
                if row['group'] != largest:
                    credit[row['label']] += row['decisions'][method]['top1']
            value = fmean(credit[k] / n for k, n in by_label.items())
            results.append(dict(reduced, metric='balanced_accuracy', method=method, value=value))
    roles._write(stage / f'{task}.jsonl', evidence)
    roles._write(stage / f'{task}-support.json', [dict(train=counts, validation=truth, validation_groups=groups, recall=by_class)])
    return results


def _run(data, arm, device, stage, words):
    rows = data['sicily-greek']
    if arm not in ARMS or any(r.get('language') != 'grc' or not r['ids'] for r in rows):
        raise ValueError('Expected a known training arm and Greek editions')
    ids = [key for row in rows for key in row['ids']]
    if len(ids) != len(set(ids)):
        raise ValueError('Repeated Greek edition')
    split = study.cohort(data, 'sicily-greek', arm)
    with ZipFile(data['snapshot']) as archive:
        paths = {Path(p).stem: p for p in isicily._verified(archive)}
        train, held = [_extract(part, archive, paths, words) for part in split]
    return [row for task in train for row in _score(task, train[task], held[task], device, stage)]


def p47(data, arm, device, stage):
    return _run(data, arm, device, stage, True)


def p48(data, arm, device, stage):
    return _run(data, arm, device, stage, False)
