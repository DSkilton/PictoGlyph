"""P66. Evaluate anonymous sign contexts against withheld editorial references."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
import json
from pathlib import Path
import re
from statistics import fmean
import unicodedata
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from ..pg_context_learning.study import ARMS, cohort
from ..pg_contextual_research import isicily
from ..pg_discovery_research import order, sources
from ..pg_extended_research.common import json_write
from ..pg_integrated_research import semantics
from ..pg_integrated_research.design import fingerprint
from ..pg_symbol_research import blind, language

DRAWS = 19
SYLLABLE = re.compile(r'(?:[djkmnpqrstwz]?[aeiou]|dwe|dwo|two|twe|nwa|pte|au|a2|a3|pu2|ra2|ra3|ro2|ta2)')


@dataclass(frozen=True)
class Stream:
    group: str
    source: str
    signs: tuple
    gaps: tuple
    roles: tuple


def _streams(group, source, events):
    for visible, items in groupby(events, key=lambda x: x is not None):
        if not visible:
            continue
        signs, words, roles = zip(*items)
        gaps = tuple((i, a != b) for i, (a, b) in enumerate(zip(words, words[1:]), 1) if a is not None and b is not None)
        anchors = tuple((i, role[1]) for i, role in enumerate(roles) if role and (not i or roles[i - 1] != role))
        yield Stream(group, source, signs, gaps, anchors)


def _greek(node, word=None, role=None, person=False):
    if node.tag in language.STOP | {'pb', 'caesura'} or node.get('cert') == 'low':
        yield None
        return
    if node.tag == 'w' or node.tag in semantics.ROLES:
        text = ''.join(node.itertext()).strip()
        simple = all(child.tag in {'hi', 'w'} and child.get('cert') != 'low' for child in list(node.iter())[1:])
        if simple and text and '|' not in language._letters(text):
            if node.tag == 'w':
                word = node if len(text.split()) == 1 else None
            elif node.tag != 'name' or person:
                role = (node, semantics.ROLES[node.tag])

    def plain(text):
        for sign in language._letters(text or ''):
            yield None if sign == '|' else (sign, word, role)

    if node.tag in language.BLOCKS:
        yield None
    yield from plain(node.text)
    for child in node:
        yield from _greek(child, word, role, person or node.tag == 'persName')
        yield from plain(child.tail)
    if node.tag in language.BLOCKS:
        yield None


def _editions(snapshot, rows):
    runs = defaultdict(list)
    with ZipFile(snapshot) as archive:
        paths = {Path(p).stem: p for p in isicily._verified(archive)}
        for row in rows:
            for identity in sorted(row['ids']):
                root = ET.fromstring(archive.read(paths[identity]))
                for node in root.iter():
                    node.tag = node.tag.rsplit('}', 1)[-1]
                edition, = root.findall('.//div[@type="edition"][@subtype="primary"]')
                if edition.get(isicily.LANG) != 'grc' or any(e.get(isicily.LANG, 'grc') != 'grc' for e in edition.iter()):
                    raise ValueError('Expected a single primary Greek edition')
                runs[row['group']].extend(_streams(row['group'], identity, _greek(edition)))
    return runs


def _linear(line):
    for i, word in enumerate(line.split()):
        parts = word.split('-')
        if len(parts) < 2 or not all(SYLLABLE.fullmatch(s) for s in parts):
            yield None
        else:
            yield from ((s, i, None) for s in parts)


def _coptic(line):
    for i, word in enumerate(unicodedata.normalize('NFD', line.lower()).split()):
        for ch in word:
            if unicodedata.category(ch) != 'Mn':
                yield (ch, i, None) if 'COPTIC' in unicodedata.name(ch, '') and ch.isalpha() else None


def _documents(cache, name, rows):
    runs = defaultdict(list)
    groups = {r['group'] for r in rows}
    if name == 'linear-b':
        path = sources.cached(cache, 'damos-corpus.json', True)
        for item in json.loads(path.read_bytes())['documents']:
            key = 'linear-b:' + str(item['trismegistos'])
            if key in groups:
                for i, line in enumerate((item['content'] or '').splitlines()):
                    runs[key].extend(_streams(key, str(i), _linear(line)))
    else:
        for file in ('cop-train.conllu', 'cop-dev.conllu'):
            key = None
            lines = sources.cached(cache, file, True).read_text(encoding='utf-8').splitlines()
            for i, line in enumerate(lines):
                if line.startswith('# newdoc id = '):
                    key = 'coptic:' + line.partition(' = ')[2].strip()
                elif key in groups and line.startswith('# text = '):
                    runs[key].extend(_streams(key, str(i), _coptic(line.partition(' = ')[2])))
    for row in rows:
        if [s for run in runs[row['group']] for s in run.signs] != row['tokens']:
            raise ValueError('Raw blind stream differs from the pinned development group')
    return runs


def _encode(streams):
    ids = {}
    sequences = [[ids.setdefault(s, len(ids)) for s in run.signs] for run in streams]
    return ids, sequences


def _fit(signs, runs, device):
    size = int(signs.max()) + 1
    prior = np.bincount(signs) / len(signs)
    edges = (signs[:-1] * size + signs[1:])[runs[:-1] == runs[1:]]
    matrix = np.bincount(edges, minlength=size ** 2).reshape(size, size)
    if device != 'cpu':
        import torch
        prior = torch.as_tensor(prior, device=device)
        matrix = torch.as_tensor(matrix, device=device)
    forward = (matrix + prior) / (matrix.sum(1)[:, None] + 1)
    reverse = (matrix.T + prior) / (matrix.sum(0)[:, None] + 1)
    if device == 'cpu':
        profile = np.sqrt(np.hstack((forward, reverse)))
        return np.log(prior / forward), profile @ profile.T / 2
    profile = torch.cat((forward, reverse), 1).sqrt()
    return (prior / forward).log().cpu().numpy(), (profile @ profile.T / 2).cpu().numpy()


def _reference(name, sign):
    if name == 'linear-b':
        return sign[-1] if re.fullmatch('[djkmnpqrstwz]?[aeiou]', sign) else None
    vowels, consonants = blind._letters(name) if name == 'sicily-greek' else ('ⲁⲉⲏⲓⲟⲩⲱ', 'ⲃⲅⲇⲍⲑⲕⲗⲙⲛⲝⲡⲣⲥⲧⲫⲭⲯ')
    if sign in vowels:
        return 'vowel'
    if sign in consonants:
        return 'consonant'


def _cases(name, held):
    gaps, roles = [], []
    for j, run in enumerate(held):
        for i, boundary in run.gaps:
            gaps.append((run.group, run.source, j, i, run.signs[i - 1], run.signs[i], boundary))
        for i, role in run.roles:
            roles.append((run.group, run.source, j, i, run.signs[i], role))
    signs = sorted({s for run in held for s in run.signs})
    families = [(s, _reference(name, s)) for s in signs if _reference(name, s)]
    cases = dict(boundaries=gaps, families=families)
    if name == 'sicily-greek':
        cases['roles'] = roles
    return cases


def _probes(task, cases, ids):
    labels = np.asarray([c[-1] for c in cases])
    if task == 'boundaries':
        a, b = (np.array([ids.get(c[i], -1) for c in cases], dtype=int) for i in (-3, -2))
        return a, b, labels.astype(bool)
    i, j = np.triu_indices(len(cases), 1)
    if task == 'roles':
        groups = np.array([c[0] for c in cases])
        keep = groups[i] != groups[j]
        i, j = i[keep], j[keep]
    signs = np.array([ids.get(c[-2], -1) for c in cases], dtype=int)
    return signs[i], signs[j], labels[i] == labels[j]


def _panel(name, task, cases, ids, train_n, models, audit):
    a, b, truth = _probes(task, cases, ids)
    known = (a >= 0) & (b >= 0)
    metric = 'boundary_auc' if task == 'boundaries' else 'pair_auc'
    key = dict(dataset=f'{name}-blind-{task}', n=len(truth), train_n=train_n, metric=metric,
               eval_sha256=fingerprint(map(repr, cases)))
    details = dict(**key, positives=int(truth.sum()), unseen=int((~known).sum()), labels=Counter(c[-1] for c in cases))
    audit[task] = details
    if not models or not truth.any() or truth.all():
        reason = 'Need two training signs, an adjacency and both positive and negative validation cases'
        details.update(reason=reason)
        return [dict(key, method=m, status='BLOCKED_DATA', reason=reason, value=None) for m in ('context', 'frequency', 'shuffled')]

    def evaluate(model):
        scores = model[0 if task == 'boundaries' else 1][a, b]
        scores = np.where(known, scores, 0. if task == 'boundaries' else .5)
        result = {metric: blind._auc(truth, scores)}
        if task == 'boundaries':
            predicted = scores > 1e-12
            result['boundary_f1'] = 2 * int((truth & predicted).sum()) / (int(predicted.sum()) + int(truth.sum()))
        return result

    draws = [evaluate(model) for model in models[2:]]
    scores = dict(context=evaluate(models[0]), frequency=evaluate(models[1]),
                  shuffled={k: fmean(r[k] for r in draws) for k in draws[0]})
    details.update(scores=scores, shuffled_draws=draws)
    if task != 'boundaries':
        details['references'] = cases
    return [dict(key, method=m, metric=k, value=v) for m, result in scores.items() for k, v in result.items()]


def _run(name, train, held, train_n, device, stage):
    ids, sequences = _encode(train)
    models = []
    if len(ids) >= 2 and any(len(seq) >= 2 for seq in sequences):
        signs, runs = blind._flatten(sequences)
        freq = np.log(np.bincount(signs) / len(signs))
        rarity = -freq[:, None] - freq[None, :]
        frequency = (rarity - np.median(rarity), np.exp(-np.abs(freq[:, None] - freq[None, :])))
        models = [_fit(signs, runs, device), frequency]
        rng = np.random.default_rng(6601)
        for _ in range(DRAWS):
            shuffled = signs[np.lexsort((rng.random(len(signs)), runs))]
            models.append(_fit(shuffled, runs, device))
    audit = dict(train_types=len(ids), train_runs=len(train), validation_runs=len(held),
                 validation_groups=len({r.group for r in held}), training_signs=sum(map(len, sequences)))
    rows = []
    for task, cases in _cases(name, held).items():
        rows.extend(_panel(name, task, cases, ids, train_n, models, audit))
    json_write(stage / f'{name}-blind.json', audit)
    return rows


def p66(data, arm, device, stage):
    if arm not in ARMS:
        raise ValueError('Expected a known training arm')
    rows = []
    for name in ('sicily-greek', 'linear-b', 'coptic'):
        if name not in data:
            continue
        train, val = cohort(data, name, arm)
        order._check(name, train, val)
        if name == 'sicily-greek':
            ids = [identity for row in data[name] for identity in row['ids']]
            if len(set(ids)) != len(ids) or any(not r['ids'] or r['language'] != 'grc' for r in data[name]):
                raise ValueError('Repeated or missing Greek edition')
            runs = _editions(data['snapshot'], train + val)
        else:
            runs = _documents(data['cache'], name, train + val)
        fit, held = ([run for row in part for run in runs[row['group']]] for part in (train, val))
        rows.extend(_run(name, fit, held, len(train), device, stage))
    return rows
