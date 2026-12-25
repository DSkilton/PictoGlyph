"""I.Sicily editorial span, translation retrieval and blind cue experiments."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ..pg_contextual_research import isicily


ROLES = {'name': 'personal_name', 'num': 'number', 'roleName': 'role', 'placeName': 'place', 'orgName': 'organisation'}
STOP = set('the and for his her him was this that who with from all they their she you has per con del dei gli che nel della delle'.split())
CUES = {
    'kinship': 'father mother son daughter parents children wife husband brother sister family child',
    'duration': 'year years day days month months aged',
    'mortality': 'died dead tomb buried burial grave deceased',
    'dedication': 'dedicated dedicate dedication dedicates dedicating',
    'divinity': 'god gods goddess deities divine',
    'civic': 'city citizens people council senate magistrate colony'
}


def _roles(node, person=False):
    if node.get('cert') == 'low' or node.tag in (isicily.BREAK - ROLES.keys()) | isicily.SKIP | {'choice'}:
        return
    if node.tag in ROLES:
        if node.tag == 'name' and not person:
            return
        if any((x is not node and x.tag not in {'w', 'hi'}) or x.get('cert') == 'low' for x in node.iter()):
            return
        visible = ET.Element('span')
        visible.text = ''.join(node.itertext())
        runs = isicily._runs(visible, 'GREEK')
        if runs:
            yield ' '.join(runs), ROLES[node.tag]
        return
    for child in node:
        yield from _roles(child, person or node.tag == 'persName')


def _words(node):
    text = ' '.join(''.join(p.itertext()) for p in node.findall('p') if not len(p))
    text = re.sub(r'\[[^\]]*\]', ' ', text)
    return ' '.join(w for w in re.findall(r'[^\W\d_]+', text) if len(w) >= 3 and w.islower() and w not in STOP)


def _read(rows, archive, paths):
    spans, pairs = [], defaultdict(list)
    for row in rows:
        found = set()
        for identity in row['ids']:
            root = ET.fromstring(archive.read(paths[identity]))
            for node in root.iter():
                node.tag = node.tag.rsplit('}', 1)[-1]
            primary = root.find('.//div[@type="edition"][@subtype="primary"]')
            if primary is None or primary.get(isicily.LANG) != 'grc':
                raise ValueError('Missing primary Greek edition')
            found.update(_roles(primary))
            letters = ''.join(isicily._runs(primary, 'GREEK'))
            targets = defaultdict(set)
            for node in root.findall('.//div[@type="translation"]'):
                lang = node.get(isicily.LANG)
                if lang in {'en', 'it'} and node.get('cert') != 'low' and (words := _words(node)):
                    targets[lang].add(words)
            for lang, options in targets.items():
                if len(options) == 1 and letters:
                    pairs[lang].append((row['group'], identity, letters, options.pop()))
        spans.extend((row['group'], text, label) for text, label in sorted(found))
    return spans, pairs


def _blocked(note, n=0):
    return dict(status='BLOCKED_DATA', metric='', value=None, baseline=None, n=n, note=note)


def _features(train, val, kind='char'):
    model = TfidfVectorizer(analyzer=kind, ngram_range=(1, 4 if kind == 'char' else 1), sublinear_tf=True, lowercase=False)
    return model.fit_transform(train), model.transform(val)


def _span_task(train, val):
    if not train or not val or len({y for _, _, y in train}) < 2:
        return _blocked('Insufficient annotated categories.', len(val))
    _, forms, labels = zip(*train)
    _, held, truth = zip(*val)
    x, q = _features(forms, held)
    truth = np.array(truth)

    def fit(a, b):
        pred = LogisticRegression(class_weight='balanced', max_iter=500).fit(a, labels).predict(b)
        return {key: float((pred[truth == key] == key).mean()) for key in sorted(set(truth))}

    def lengths(words):
        return np.array([[len(w), len(w.split())] for w in words])

    recall = fit(x, q)
    control = fit(lengths(forms), lengths(held))
    known = set(forms)
    return dict(status='COMPLETE', metric='balanced_accuracy', value=float(np.mean(list(recall.values()))),
                baseline=float(np.mean(list(control.values()))), n=len(val), train=len(train),
                unseen_forms=sum(w not in known for w in held), recall=recall, length_control=control,
                validation_counts=dict(Counter(truth.tolist())),
                note='Editorial span type from visible Greek letters vs length and word count. Boundaries supplied. Repeated forms within a group and category count once. No dictionary senses.')


def _reciprocal(scores, truth):
    """Average reciprocal rank over all positions tied at the target score."""
    target = scores[np.arange(len(truth)), truth, None]
    above = (scores > target).sum(axis=1)
    tied = (scores == target).sum(axis=1)
    harmonic = np.r_[0., np.cumsum(1 / np.arange(1, scores.shape[1] + 1))]
    return (harmonic[above + tied] - harmonic[above]) / tied


def _translation_task(train, val, seed):
    results = {}
    for lang in ('en', 'it'):
        fit, held = train.get(lang, []), val.get(lang, [])
        if not held:
            continue
        candidates = sorted({r[3] for r in held})
        if len(fit) < 2 or len(candidates) < 2:
            return _blocked('Insufficient translation pairs or distinct candidates for ' + lang)
        x, q = _features([r[2] for r in fit], [r[2] for r in held])
        t, c = _features([r[3] for r in fit], candidates, 'word')
        targets = {word: j for j, word in enumerate(candidates)}
        truth = [targets[r[3]] for r in held]
        left, right = q @ x.T, t @ c.T
        scores = (left @ right).toarray()
        order = np.random.default_rng(seed).permutation(len(fit))
        mrr = _reciprocal(scores, truth)
        shuffle = _reciprocal((left @ right[order]).toarray(), truth)
        known = {r[3] for r in fit}
        fresh = np.array([r[3] not in known for r in held])
        results[lang] = dict(train=len(fit), n=len(held), candidates=len(candidates), mrr=float(mrr.mean()),
                             shuffled_mrr=float(shuffle.mean()), zero_vector_queries=int((c[truth].getnnz(axis=1) == 0).sum()),
                             unseen_translations=int(fresh.sum()), unseen_mrr=float(mrr[fresh].mean()) if fresh.any() else None,
                             chance_mrr=float(np.mean(1 / np.arange(1, len(candidates) + 1))))
    if not results:
        return _blocked('No aligned validation translations.')
    n = sum(item['n'] for item in results.values())
    def mean(key):
        return sum(item['n'] * item[key] for item in results.values()) / n
    return dict(status='COMPLETE', metric='translation_mrr', value=mean('mrr'), baseline=mean('shuffled_mrr'), n=n,
                languages=results, note='Rank distinct normalised modern translations within each language vs shuffled training pairs. Identical candidates collapse, capitalised words are omitted, unresolved ties receive expected credit. Editorial parallels only.')


def _opaque(train, queries, seed):
    symbols = sorted(set(''.join(train)))
    lookup = {c: chr(0xE000 + int(i)) for c, i in zip(symbols, np.random.default_rng(seed).permutation(len(symbols)))}
    def encode(data):
        return [''.join(lookup.get(c, '?') for c in text) for text in data]
    return encode(train), encode(queries)


def _blind_task(train, val, seed):
    if len(train) < 2 or len(val) < 2:
        return _blocked('Insufficient English translation anchors.', len(val))
    fit, queries = _opaque([r[2] for r in train], [r[2] for r in val], seed)
    x, q = _features(fit, queries)
    weights = (q @ x.T).toarray() ** 2
    order = np.random.default_rng(seed).permutation(len(train))
    cues = {name: set(words.split()) for name, words in CUES.items()}

    def targets(records):
        return np.array([[bool(set(r[3].split()) & cue) for cue in cues.values()] for r in records])

    anchors = targets(train)
    predictions = []
    lengths = np.log(np.array(list(map(len, queries))))[:, None] - np.log(np.array(list(map(len, fit))))[None, :]
    for kernel, y in ((weights, anchors), (weights, anchors[order]), (np.exp(-8 * lengths ** 2), anchors)):
        predictions.append((kernel @ y + y.mean(axis=0)) / (kernel.sum(axis=1, keepdims=True) + 1))
    truth = targets(val)
    details = {}
    for i, name in enumerate(cues):
        if truth[:, i].all() or not truth[:, i].any():
            continue
        auc, control, length = (float(roc_auc_score(truth[:, i], scores[:, i])) for scores in predictions)
        details[name] = dict(auc=auc, shuffled_auc=control, length_auc=length, train_positives=int(anchors[:, i].sum()),
                             positives=int(truth[:, i].sum()))
    if not details:
        return _blocked('No varying validation cues.', len(val))
    return dict(status='COMPLETE', metric='cue_macro_auc', value=float(np.mean([d['auc'] for d in details.values()])),
                baseline=0.5, n=len(val), train=len(train), cues=details,
                shuffled_auc=float(np.mean([d['shuffled_auc'] for d in details.values()])),
                length_auc=float(np.mean([d['length_auc'] for d in details.values()])),
                note='Opaque sign IDs with training translation anchors vs a constant prior. Validation translations enter scoring only. Exploratory English word families, no direct sign gloss or independent decipherment.')


def _tracked(result, train, val):
    data = json.dumps(sorted(val), ensure_ascii=False, separators=(',', ':')).encode()
    return result | dict(train_groups=len({r[0] for r in train}), validation_groups=len({r[0] for r in val}),
                         validation_keys_sha256=sha256(data).hexdigest())


def _aligned_keys(pairs):
    return [(group, identity, lang, text, target) for lang, records in pairs.items() for group, identity, text, target in records]


def run(train, val, seed, snapshot, include_bridge=False):
    if any(r['split'] != side for side, rows in [('train', train), ('validation', val)] for r in rows):
        raise ValueError('Development partitions only')
    groups, ids = [r['group'] for r in train + val], [i for r in train + val for i in r['ids']]
    if len(groups) != len(set(groups)) or len(ids) != len(set(ids)):
        raise ValueError('Repeated group or inscription')
    with ZipFile(snapshot) as archive:
        paths = {Path(p).stem: p for p in isicily._verified(archive)}
        a, aligned = _read(train, archive, paths)
        b, held = _read(val, archive, paths)
    result = dict(P15=_tracked(_span_task(a, b), a, b),
                P16=_tracked(_translation_task(aligned, held, seed), _aligned_keys(aligned), _aligned_keys(held)),
                P17=_tracked(_blind_task(aligned['en'], held['en'], seed), aligned['en'], held['en']))
    if include_bridge:
        from . import bridge
        paired = bridge.run(train, val, aligned['en'], held['en'], seed, _blind_task)
        result['P18b'] = _tracked(paired, aligned['en'], held['en'])
    return result
