"""P27 and P28. Learn token associations from paired sections, never from word links."""

from __future__ import annotations

import hashlib
import itertools
import math
import random
from collections import defaultdict
from statistics import fmean

import numpy as np

SEEDS = (17, 42, 73)
ARMS = ("selected-17", "selected-42", "selected-73", "full")
FOLDS = 3


def partition(ids, fold, arm):
    ordered = sorted(ids)
    if len(ordered) < 9:
        raise ValueError("At least nine common sections required")
    lo, hi = fold * len(ordered) // FOLDS, (fold + 1) * len(ordered) // FOLDS
    test = ordered[lo:hi]
    train = ordered[:lo] + ordered[hi:]
    if arm != "full":
        seed = int(arm.split("-")[1])
        train = sorted(random.Random(seed + fold * 101).sample(train, len(train)//2))
    return train, test


def relative_distance(m, n):
    return np.abs((np.arange(m)[:, None]+0.5)/m - (np.arange(n)[None, :]+0.5)/n)


class Lexicon:
    """Smoothed conditional counts from soft alignments with a weak order prior."""

    def __init__(self, pairs):
        self.left, self.right = {}, {}
        for x, y in pairs:
            for seq, vocab in ((x, self.left), (y, self.right)):
                for v in seq:
                    vocab.setdefault(v, len(vocab)+1)
        shape = (len(self.left)+1, len(self.right)+1)
        counts = np.full(shape[1], 0.5)
        batches = []
        for x, y in pairs:
            a, b = self.encode(x, y)
            counts += np.bincount(b, minlength=len(counts))
            batches.append((a[:, None], b[None, :], np.exp(-5 * relative_distance(len(a), len(b)))))
        prior = counts / counts.sum()
        lift = np.ones(shape)
        for _ in range(5):
            mass = np.zeros(shape)
            for a, b, diagonal in batches:
                weights = diagonal * lift[a, b]
                weights /= weights.sum(axis=1, keepdims=True)
                np.add.at(mass, (a, b), weights)
            posterior = (mass + 2*prior) / (mass.sum(axis=1, keepdims=True) + 2)
            lift = posterior / prior
        self.strength = np.maximum(np.log(lift), 0)
        self.strength[:, 0] = 0
        self.ratio = float(np.median([len(y)/len(x) for x, y in pairs]))

    def encode(self, x, y):
        return np.array([self.left.get(v, 0) for v in x]), np.array([self.right.get(v, 0) for v in y])

    def evidence(self, x, y):
        a, b = self.encode(x, y)
        return self.strength[np.ix_(a, b)]

    def section_scores(self, x, y):
        weights = self.evidence(x, y)
        lexical = (weights.max(axis=1).mean()+weights.max(axis=0).mean())/2
        length = -abs(math.log(len(y)/(len(x)*self.ratio)))
        return float(lexical), length


def credit(scores, positives):
    """Expected top-1 credit for random resolution of a numerical tie."""
    top = np.flatnonzero(np.isclose(scores, np.max(scores), rtol=0, atol=1e-12))
    return sum(int(i) in positives for i in top)/len(top)


def token_rows(section, x, y, model, control, gold):
    position = -5 * relative_distance(len(x), len(y))
    lexical = model.evidence(x, y)
    predictions = {"position": position, "lexicon": lexical, "combined": lexical + position,
                   "shuffled": control.evidence(x, y) + position}
    rows = []
    for i, positives in sorted(gold.items()):
        score = predictions["combined"][i]
        winner = int(score.argmax())
        tied = int(np.isclose(score, score.max(), rtol=0, atol=1e-12).sum())
        rows.append({"section": section, "index": i, "candidates": len(y), "positives": len(positives),
                     "seen": int(x[i] in model.left), "random": len(positives)/len(y),
                     "prediction": winner if tied == 1 else None, "gold_indices": sorted(positives),
                     **{method: credit(values[i], positives) for method, values in predictions.items()}})
    return rows


def passage_row(section, x, candidates, model, control):
    values = [model.section_scores(x, y) for _, y in candidates]
    lex = np.array([v for v, _ in values])
    length = np.array([v for _, v in values])
    shuffled = np.array([control.section_scores(x, y)[0] for _, y in candidates])
    scores = {"length": length, "lexicon": lex, "combined": lex + length, "shuffled": shuffled + length}
    positives = {k for k, (identifier, _) in enumerate(candidates) if identifier == section}
    if len(positives) != 1:
        raise ValueError("Missing or duplicate passage target")
    winners = np.flatnonzero(np.isclose(scores["combined"], scores["combined"].max(), rtol=0, atol=1e-12))
    return {"section": section, "candidates": len(candidates), "random": 1/len(candidates),
            "predicted_sections": sorted(candidates[i][0] for i in winners),
            **{method: credit(values, positives) for method, values in scores.items()}}


def experiment(corpus, source, target, arm):
    x, y = corpus.texts[source], corpus.texts[target]
    ids = x.keys() & y.keys()
    token, passage, folds = [], [], []
    for fold in range(FOLDS):
        train, test = partition(ids, fold, arm)
        pairs = [(x[i], y[i]) for i in train]
        model = Lexicon(pairs)
        perm = train.copy()
        random.Random(203 + fold).shuffle(perm)
        shifted = dict(zip(perm, perm[1:] + perm[:1]))
        control = Lexicon([(x[i], y[shifted[i]]) for i in train])
        candidates = [(i, y[i]) for i in test]
        random.Random(817+fold).shuffle(candidates)
        folds.append({"train": train, "held_out": test, "shuffled_targets": [shifted[i] for i in train]})
        for i in test:
            passage.append(passage_row(i, x[i], candidates, model, control))
            token.extend(token_rows(i, x[i], y[i], model, control, corpus.gold.get((source, target, i), {})))
    if not token or len(passage) != len(ids):
        raise ValueError("Missing evaluation data")
    by_section = defaultdict(list)
    for row in token:
        by_section[row["section"]].append(row["combined"])
    p27 = {"n": len(token), "eligible_occurrences": sum(len(x[i]) for i in ids),
           "sections": len(by_section), "seen_fraction": fmean(r["seen"] for r in token),
           "macro_combined": fmean(fmean(v) for v in by_section.values()),
           **{k: fmean(row[k] for row in token) for k in ("random", "position", "lexicon", "shuffled", "combined")}}
    p28 = {"n": len(passage), "min_candidates": min(r["candidates"] for r in passage),
           "max_candidates": max(r["candidates"] for r in passage),
           **{k: fmean(row[k] for row in passage) for k in ("random", "length", "lexicon", "shuffled", "combined")}}
    return {"P27": p27, "P28": p28, "folds": folds}, token, passage


def run(corpus, arms=ARMS):
    results = {}
    detailed = {"P27": [], "P28": []}
    for source, target in itertools.permutations("HDG", 2):
        pair = source + target
        results[pair] = {}
        for arm in arms:
            report, tokens, passages = experiment(corpus, source, target, arm)
            for phase, rows in (("P27", tokens), ("P28", passages)):
                identity = [(row["section"], row.get("index"), row["candidates"]) for row in rows]
                stamp = hashlib.sha256(repr(identity).encode()).hexdigest()
                if results[pair] and next(iter(results[pair].values()))[phase]["queries_sha256"] != stamp:
                    raise ValueError("Unpaired evaluation")
                report[phase]["queries_sha256"] = stamp
                for row in rows:
                    record = {"direction": pair, "arm": arm, **row}
                    if phase == "P27" and arm == "full" and row["prediction"] is not None:
                        i, j = row["index"], row["prediction"]
                        k = row["section"]
                        record["source_form"] = corpus.forms[source][corpus.texts[source][k][i]]
                        record["predicted_form"] = corpus.forms[target][corpus.texts[target][k][j]]
                    detailed[phase].append(record)
            results[pair][arm] = report
    return results, detailed
