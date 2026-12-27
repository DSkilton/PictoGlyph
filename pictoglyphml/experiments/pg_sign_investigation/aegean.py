"""P62. Test anonymous cross-script profiles against an external catalogue key."""
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np

from ..pg_context_learning.study import cohort
from ..pg_discovery_research.order import _check
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint


def glyphs():
    a, b = {}, {}
    for i in range(0x10600, 0x10780):
        if match := re.fullmatch(r"LINEAR A SIGN AB([0-9]+)", unicodedata.name(chr(i), "")):
            a["AB" + str(int(match[1]))] = chr(i)
    for i in range(0x10000, 0x10080):
        if match := re.fullmatch(r"LINEAR B SYLLABLE B[0-9]+ ([A-Z0-9]+)", unicodedata.name(chr(i), "")):
            b[match[1].lower()] = chr(i)
    return a, b


def key():
    a, b = glyphs()
    pairs = {}
    for code, char in b.items():
        catalogue = "AB" + str(int(unicodedata.name(char).split()[3][1:]))
        if catalogue in a:
            pairs[catalogue] = code
    return pairs


def sigla_docs(cache):
    docs = defaultdict(list)
    for doc in json.loads((cache / "sigla-corpus.json").read_bytes())["documents"]:
        label = doc["id"].replace("<", "").replace(">", "")
        parent = re.match(r"^([^0-9]+[0-9]+)", label)
        if not parent:
            raise ValueError("Unrecognised SigLA shelfmark")
        docs["linear-a:" + parent[1]].append(doc)
    return docs


def sign(item):
    if item["kind"] != "blank" and item["series"] in ("A", "AB") and type(item["number"]) is int:
        return item["series"] + str(item["number"])


def _words_a(rows, docs):
    for row in rows:
        for doc in docs[row["group"]]:
            for word, items in groupby(doc["attestations"], lambda x: x["word"]):
                items = list(items)
                if word is not None and len(items) >= 2 and all(x["kind"] == "syllable" and sign(x) for x in items):
                    yield [sign(x) for x in items]


def panels(data, name, arm):
    train, val = cohort(data, name, arm)
    _check(name, train, val)
    return train, val


def words(data, arm):
    docs = sigla_docs(data["cache"])
    a = [list(_words_a(rows, docs)) for rows in panels(data, "linear-a", arm)]
    b = [[word for row in rows for word in row["sequences"] if len(word) >= 2] for rows in panels(data, "linear-b", arm)]
    return *a, *b


def _encode(runs):
    table = {}
    ids = [[table.setdefault(token, len(table)) for token in word] for word in runs]
    return table, ids


def _profiles(ids, size):
    stats = np.zeros((size, 5))
    links = np.zeros((size, size))
    for word in ids:
        counts = Counter(word)
        for i, token in enumerate(word):
            stats[token] += (1, i == 0, i == len(word) - 1, len(word) == 2, counts[token] > 1)
            if i:
                links[word[i-1], token] += 1
    count = stats[:, :1]
    features = [stats[:, 1:] / count]
    for context in (links, links.T):
        probabilities = context / np.maximum(1, context.sum(1, keepdims=True))
        features.append((probabilities ** 2).sum(1, keepdims=True))
    return np.hstack(features), np.log(count / count.sum())


def _distances(a, b, device):
    if str(device).startswith("cuda"):
        import torch
        x, y = (torch.as_tensor(z, device=device) for z in (a, b))
        return ((x[:, None] - y) ** 2).sum(-1).cpu().numpy().round(12)
    return ((a[:, None] - b) ** 2).sum(-1).round(12)


def _credits(scores):
    order = np.sort(scores, axis=1)
    rr = np.r_[0, np.cumsum(1 / np.arange(1, scores.shape[1] + 1))]
    lo = np.array([np.searchsorted(s, v, "left") for s, v in zip(order, scores)])
    hi = np.array([np.searchsorted(s, v, "right") for s, v in zip(order, scores)])
    return np.stack([np.clip((k - lo) / (hi - lo), 0, 1) for k in (1, 3)] + [(rr[hi] - rr[lo]) / (hi - lo)], axis=-1)


def _evaluate(a, b, distances, val_a, val_b, train_n, stage):
    reference = key()
    questions = [(t, reference[t]) for t in sorted({t for word in val_a for t in word}) if t in reference]
    digest = fingerprint([repr(val_a), repr(val_b), repr(questions)])
    common = dict(dataset="linear-a-to-b", eval_sha256=digest, n=len(questions), train_n=train_n)
    methods = ("profile", "frequency", "shuffled")
    metrics = ("top1", "top3", "mrr")
    audit = dict(unicode_version=unicodedata.unidata_version, reference=reference, b_candidates=list(b), queries=[],
                 validation_a_words=len(val_a), validation_b_words=len(val_b), eval_sha256=digest)
    if len(questions) < 2 or len(a) < 2 or len(b) < 4:
        json_write(stage / "p62-correspondence.json", audit)
        return [dict(common, method=m, metric=k, value=None, status="BLOCKED_DATA",
                     reason="Need two reference queries, two training A signs and at least four B candidates")
                for m in methods for k in metrics]
    scores = {method: _credits(dist) for method, dist in distances.items()}
    totals = defaultdict(list)
    candidates = list(b)
    for x, y in questions:
        i, j = a.get(x), b.get(y)
        query = dict(a=x, b=y, seen_a=i is not None, seen_b=j is not None)
        for method, dist in distances.items():
            value = scores[method][i, j] if i is not None and j is not None else np.zeros(3)
            totals[method].append(value)
            query[method] = [] if i is None else [candidates[p] for p in np.flatnonzero(dist[i] == dist[i].min())]
            query[method + "_top3"] = float(value[1])
            if i is not None:
                near = np.partition(dist[i], 2)[2]
                query[method + "_shortlist"] = sorted(
                    [(candidates[p], float(dist[i, p])) for p in np.flatnonzero(dist[i] <= near)], key=lambda pair: pair[1])
        totals["shuffled"].append(scores["profile"][i].mean(0) if i is not None and j is not None else np.zeros(3))
        audit["queries"].append(query)
    json_write(stage / "p62-correspondence.json", audit)
    return [dict(common, method=method, metric=metric, value=float(value))
            for method in methods for metric, value in zip(metrics, np.mean(totals[method], axis=0))]


def p62(data, arm, device, stage):
    train_a, val_a, train_b, val_b = words(data, arm)
    a, left = _encode(train_a)
    b, right = _encode(train_b)
    distances = {}
    if a and b:
        profiles = zip(_profiles(left, len(a)), _profiles(right, len(b)))
        distances = {method: _distances(x, y, device) for method, (x, y) in zip(("profile", "frequency"), profiles)}
    return _evaluate(a, b, distances, val_a, val_b, len(train_a) + len(train_b), stage)


def prepare(cache, offline):
    from .numbers import prepare as prepare_numbers
    return prepare_numbers(cache, offline)


def p63(data, arm, device, stage):
    from .numbers import run
    return run(data, arm, device, stage)
