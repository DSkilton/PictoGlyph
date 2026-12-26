"""P32 exploratory check. Recover word presence in a coarse parallel window from a pair of signs."""
from __future__ import annotations

import hashlib
import json
import random
from statistics import fmean

import numpy as np

from ..pg_contextual_research.comparisons import write_records
from ..pg_rosetta_research import signs
from ..pg_rosetta_research.align import ARMS


def pairs(text):
    return sorted({part[i:i+2] for part in text.split("|") for i in range(len(part)-1)})


def opposite(mapping, held):
    anchors = sorted(mapping)
    if len(anchors) != 14:
        raise ValueError("Expected fourteen Berlin lines")
    return anchors[(anchors.index(held) + 7) % 14]


def partition(mapping, held, arm):
    if arm not in ARMS or not mapping[held]:
        raise ValueError("Unknown arm or unanchored line")
    foil = opposite(mapping, held)
    if not mapping[foil] or not mapping[held].isdisjoint(mapping[foil]):
        raise ValueError("Overlapping sign comparison windows")
    exclude = mapping[held] | mapping[foil]
    train = sorted(k for k, sections in mapping.items() if sections and not sections.intersection(exclude))
    if arm != "full":
        train = sorted(random.Random(held*101 + int(arm.split("-")[1])).sample(train, len(train)//2))
    if len(train) < 2:
        raise ValueError("Too few independent training windows")
    return train


def _presence(rows, keys):
    vocabulary = sorted(set().union(*(rows[k] for k in keys)))
    if not vocabulary:
        raise ValueError("No training features")
    return vocabulary, np.asarray([[item in rows[k] for item in vocabulary] for k in keys], dtype="f")


def _rank(patterns, words, train, held, device):
    import torch

    vocab, x = _presence(patterns, train)
    labels, y = _presence(words, train)
    order = list(range(len(train)))
    random.Random(203 + held).shuffle(order)
    shuffled = np.empty_like(y)
    shuffled[order] = y[order[1:] + order[:1]]
    a = torch.as_tensor(x, device=device)
    b = torch.as_tensor(np.stack([y, shuffled]), device=device)
    overlap = a.T @ b
    normal = a.sum(0)[:, None] + b.sum(1)[:, None, :] - overlap
    paired, control = (overlap / normal).cpu().numpy()
    frequency = y.sum(0)
    index = {s: i for i, s in enumerate(vocab)}
    for pattern in sorted(patterns[held]):
        j = index.get(pattern)
        for name, scores in (("frequency", frequency), ("cooccurrence", paired[j] if j is not None else None),
                             ("shuffled_windows", control[j] if j is not None else None)):
            leaders = [] if scores is None else [labels[i] for i in np.flatnonzero(scores == scores.max())]
            yield dict(line=held, signs=pattern, method=name, predicted=leaders, seen=j is not None,
                       train_lines=train, train_words=len(labels))


def run(corpus, berlin, archive, arm, device, output):
    lines, _ = signs.decode(berlin)
    mapping = signs.section_map(archive)
    if sorted(lines) != sorted(mapping):
        raise ValueError("Berlin and Ugarit line anchors differ")
    patterns = {k: set(pairs(text)) for k, text in lines.items()}
    records, rows = [], []
    for stream in "DG":
        words = {k: {corpus.forms[stream][i] for section in sections for i in corpus.texts[stream].get(section, ())}
                 for k, sections in mapping.items()}
        if not all(words.values()):
            raise ValueError("Missing target stream for mapped window")
        fingerprint = [(k, sorted(patterns[k]), sorted(words[k])) for k in sorted(lines)]
        stamp = hashlib.sha256(json.dumps(fingerprint, ensure_ascii=False).encode()).hexdigest()
        data = []
        for k in sorted(lines):
            train = partition(mapping, k, arm)
            foil = opposite(mapping, k)
            for item in _rank(patterns, words, train, k, device):
                winners = item["predicted"]
                hit = fmean(w in words[k] for w in winners) if winners else 0.
                other = fmean(w in words[foil] for w in winners) if winners else 0.
                data.append(dict(item, stream=stream, window_hit=hit, window_minus_foil=hit - other,
                                 foil=foil, foil_hit=other, sections=sorted(mapping[k])))
        records.extend(data)
        for method in ("frequency", "cooccurrence", "shuffled_windows"):
            subset = [r for r in data if r["method"] == method]
            for field in ("window_hit", "window_minus_foil"):
                by_line = [fmean(r[field] for r in subset if r["line"] == k) for k in sorted(lines)]
                rows.append(dict(dataset="rosetta-signs-" + stream, metric="equal_line_" + field, method=method,
                                 n=len(subset), train_n=None, train_lines_min=min(len(r["train_lines"]) for r in subset),
                                 train_lines_max=max(len(r["train_lines"]) for r in subset), value=fmean(by_line),
                                 eval_sha256=stamp, supported=sum(r["seen"] for r in subset),
                                 abstentions=sum(not r["predicted"] for r in subset)))
    write_records(output / "sign-windows.jsonl", records)
    return rows
