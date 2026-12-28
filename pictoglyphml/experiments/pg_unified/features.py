"""Build training-only occurrence tables and candidate evidence in a common feature space."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib

import numpy as np
import torch

FIELDS = ("site", "period", "object_type", "motif")
TASKS = ("next", "missing")
STREAMS = {
    "linear-a": ("Linear A", "sign"),
    "linear-b": ("Linear B", "syllabogram"),
    "indus": ("Indus", "sign"),
    "coptic": ("Coptic", "letter"),
    "cuneiform": ("Cuneiform", "sign"),
    "egyptian-tomb-texts": ("Egyptian hieroglyphs", "sign"),
    "rosetta-H": ("Egyptian hieroglyphs", "word"),
    "rosetta-D": ("Demotic", "word"),
    "rosetta-G": ("Greek", "word"),
    "sicily-greek": ("Greek", "letter"),
    "lire": ("Latin", "letter"),
}
RELATIONS = ("after", "before", "prefix", "suffix", "frame", *FIELDS)
FEATURES = ("prior", "support", "repeat_left", "repeat_right", "interior",
            *(column for relation in RELATIONS for column in (relation + "_lift", relation + "_strength")))
META_START = len(FEATURES) - 2 * len(FIELDS)


def group_key(row):
    if row["corpus"].startswith("rosetta-"):
        return "stone:" + row["group"].partition(":")[2]
    return row["group"]


def fold(row):
    digest = hashlib.sha256(("P115." + group_key(row)).encode()).digest()
    return int.from_bytes(digest[:8], "big") % 5


def partition(rows):
    data = defaultdict(lambda: {"train": [], "validation": []})
    seen, sides = set(), {}
    for row in rows:
        stream, group, side = row["corpus"], row["group"], row["split"]
        if stream not in STREAMS or side not in data[stream] or not group or group in seen:
            raise ValueError("Duplicate, unknown or held-out input")
        if sides.setdefault(group_key(row), side) != side:
            raise ValueError("A source group cannot cross partitions")
        seen.add(group)
        if (row.get("ordered") is False or not row["sequences"]
                or any(not run or not all(isinstance(t, str) and t.strip() for t in run) for run in row["sequences"])):
            raise ValueError("Expected ordered tokens and intact runs")
        data[stream][side].append(row)
    if not data or any(not all(parts.values()) for parts in data.values()):
        raise ValueError("Both development partitions are required")
    return dict(sorted(data.items()))


def metadata(row):
    return tuple(str(row.get(k) or "").strip().casefold() for k in FIELDS)


def contexts(left, right, attrs):
    return (("after", left[-1]) if left else (),
            ("before", right[0]) if right else (),
            ("prefix", *left) if len(left) == 2 else (),
            ("suffix", *right) if len(right) == 2 else (),
            ("frame", left[-1], right[0]) if left and right else (),
            *((field, value) if value else () for field, value in zip(FIELDS, attrs, strict=True)))


def build(rows):
    if not rows or len({r["corpus"] for r in rows}) != 1 or any(r["split"] != "train" for r in rows):
        raise ValueError("Memory requires one training inventory")
    tables = defaultdict(Counter)
    for row in rows:
        attrs = metadata(row)
        for run in row["sequences"]:
            tables["all"].update(run)
            for i, token in enumerate(run):
                for key in contexts(run[max(0, i-2):i], run[i+1:i+3], attrs):
                    if key:
                        tables[key][token] += 1
    vocab = {token: i for i, token in enumerate(sorted(tables["all"]))}
    if len(vocab) < 2:
        raise ValueError("Insufficient training inventory")
    ids = {key: i for i, key in enumerate(tables, 1)}
    counts = np.zeros((len(tables) + 1, len(vocab)), dtype=np.int32)
    for key, freq in tables.items():
        for token, n in freq.items():
            counts[ids[key], vocab[token]] = n
    return dict(vocab=vocab, ids=ids, counts=torch.from_numpy(counts), parents=len(rows))


@dataclass(frozen=True)
class Query:
    group: str
    left: tuple
    right: tuple
    attrs: tuple
    target: str | None = None

    @property
    def task(self):
        return "missing" if self.right else "next"


def questions(rows):
    for row in rows:
        attrs = metadata(row)
        for seq in row["sequences"]:
            for i in range(1, len(seq)):
                left = tuple(seq[max(0, i-2):i])
                yield Query(row["group"], left, (), attrs, seq[i])
                if i + 1 < len(seq):
                    yield Query(row["group"], left, tuple(seq[i+1:i+3]), attrs, seq[i])


class Evidence:
    def __init__(self, memory):
        self.vocab = memory["vocab"]
        self.ids = memory["ids"]
        self.counts = memory["counts"].numpy()
        self.totals = self.counts.sum(1).astype(np.float32)
        self.freq = self.counts[self.ids["all"]].astype(np.float32)
        self.prior = self.freq / self.freq.sum()

    def features(self, queries, candidates=None):
        indices = np.array([[self.ids.get(k, 0) for k in contexts(q.left, q.right, q.attrs)]
                            for q in queries], dtype=np.int64)
        if candidates is None:
            candidates = np.arange(len(self.vocab))[None, :]
        shape = (len(queries), candidates.shape[1], len(FEATURES))
        result = np.empty(shape, dtype=np.float32)
        prob = self.prior[candidates]
        result[:, :, 0] = np.log(prob * len(self.vocab))
        result[:, :, 1] = np.log1p(self.freq[candidates]) / 5
        left = np.array([self.vocab.get(q.left[-1], -1) if q.left else -1 for q in queries])
        right = np.array([self.vocab.get(q.right[0], -1) if q.right else -1 for q in queries])
        result[:, :, 2] = left[:, None] == candidates
        result[:, :, 3] = right[:, None] == candidates
        result[:, :, 4] = np.array([bool(q.right) for q in queries])[:, None]
        for i, k in enumerate(indices.T):
            count = self.counts[k[:, None], candidates]
            mass = 4. if i < 5 else 32.
            support = self.totals[k, None]
            lift = (count + mass * prob) / ((support + mass) * prob)
            result[:, :, 5 + 2 * i] = np.log(lift)
            result[:, :, 6 + 2 * i] = np.log1p(support) / 5
        return result

    def target(self, queries):
        return np.array([self.vocab.get(q.target, -1) for q in queries])

    def explain(self, query, token):
        keys = contexts(query.left, query.right, query.attrs)
        counts = [int(self.counts[self.ids.get(k, 0), self.vocab[token]]) for k in keys]
        return dict(token=token, frequency=int(self.freq[self.vocab[token]]), after_left=counts[0],
                    before_right=counts[1], frame=counts[4],
                    metadata={k: n for k, n, key in zip(FIELDS, counts[5:], keys[5:]) if key in self.ids})
