"""Fit the original Rosetta association model, an order control and a supervised comparison."""

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..pg_rosetta_research import align


def normalise(form, language):
    form = form.casefold().strip(".,;·")
    if language == "G":
        return "".join(c for c in unicodedata.normalize("NFD", form) if c.isalpha())
    form = form.replace("ꞽ", "i").replace("(", "").replace(")", "")
    return re.sub(r"\.w$", "", form)


class Lookup:
    def __init__(self, forms, language):
        self.exact = set(forms)
        self.canonical = {}
        for word, _ in Counter(forms).most_common():
            self.canonical.setdefault(normalise(word, language), word)
        self.language = language

    def map(self, tokens, raw=False):
        return tuple(t if raw or t in self.exact else self.canonical.get(normalise(t, self.language), t) for t in tokens)


@dataclass(frozen=True)
class Frozen:
    direction: str
    arm: str
    train: tuple
    model: align.Lexicon
    source: Lookup
    target: Lookup
    linked: np.ndarray
    shuffled: tuple
    shift: tuple
    fingerprint: str


def supervised(model, pairs, links):
    mass = np.zeros_like(model.strength)
    prior = np.full(mass.shape[1], 0.5)
    for (x, y), gold in zip(pairs, links):
        a, b = model.encode(x, y)
        prior += np.bincount(b, minlength=len(prior))
        for i, matches in gold.items():
            for j in sorted(matches):
                mass[a[i], b[j]] += 1/len(matches)
    prior /= prior.sum()
    lift = ((mass+2*prior)/(mass.sum(axis=1, keepdims=True)+2))/prior
    return np.maximum(np.log(lift), 0)


def fit(data, direction, arm, repeats=1):
    a, b = direction
    ids = sorted(data.texts[a].keys() & data.texts[b].keys())
    if arm != "full":
        ids = sorted(random.Random(int(arm.split("-")[-1])).sample(ids, len(ids)//2))
    if len(ids) < 2:
        raise ValueError("Insufficient training sections")

    def forms(lang, i):
        return tuple(data.forms[lang][k] for k in data.texts[lang][i])

    pairs = [(forms(a, i), forms(b, i)) for i in ids]
    model = align.Lexicon(pairs)
    linked = supervised(model, pairs, [data.gold.get((a, b, i), {}) for i in ids])
    inputs = [Lookup([token for p in pairs for token in p[index]], lang)
              for index, lang in enumerate(direction)]
    controls, shifts = [], []
    for j in range(repeats):
        order = list(range(len(ids)))
        random.Random(203+j).shuffle(order)
        shifted = dict(zip(order, order[1:] + order[:1]))
        control = align.Lexicon([(x, pairs[shifted[k]][1]) for k, (x, _) in enumerate(pairs)])
        rows = [0] + [control.left[t] for t in model.left]
        cols = [0] + [control.right[t] for t in model.right]
        controls.append(control.strength[np.ix_(rows, cols)])
        shifts.append([ids[shifted[k]] for k in range(len(ids))])
    digest = hashlib.sha256(json.dumps([direction, ids, pairs, shifts], ensure_ascii=False).encode())
    for weights in (model.strength, linked, *controls):
        weights.setflags(write=False)
        digest.update(weights.astype("<f8").tobytes())
    return Frozen(direction, arm, tuple(ids), model, *inputs, linked, tuple(controls), tuple(shifts), digest.hexdigest())


def freeze(data):
    return [fit(data, d, arm, 99 if arm == "full" else 1) for d in ("DG", "GD") for arm in align.ARMS]
