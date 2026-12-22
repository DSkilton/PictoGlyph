from collections import Counter, defaultdict

import numpy as np

from .metrics import ranked_labels, shuffled_indices


def examples(rows, radius, mode):
    sequences = defaultdict(dict)
    for row in rows:
        position = int(row["position"])
        seq = sequences[row["sequence_id"]]
        if position in seq:
            raise ValueError("Duplicate sequence position")
        if seq and any(item["group"] != row["group"] or item["script"] != row["script"] for item in seq.values()):
            raise ValueError("Sequence spans groups or script namespaces")
        seq[position] = row
    offsets = list(range(-radius, 0)) + (list(range(1, radius + 1)) if mode == "masked" else [])
    return [tuple(sequences[r["sequence_id"]].get(int(r["position"]) + i, {}).get("label", "") for i in offsets) for r in rows]


class Ngram:
    def __init__(self, radius, mode, alpha=1.):
        self.radius, self.mode, self.alpha = radius, mode, alpha

    def fit(self, contexts, labels):
        self.classes = np.array(sorted(set(labels)))
        self.lookup = {label: i for i, label in enumerate(self.classes)}
        self.prior = np.ones(len(self.classes), dtype=float)
        self.counts = defaultdict(Counter)
        for context, label in zip(contexts, labels, strict=True):
            k = self.lookup[label]
            self.prior[k] += 1
            for key in self.keys(context):
                self.counts[key][k] += 1
        self.prior /= self.prior.sum()
        return self

    def keys(self, context):
        left = context[:self.radius]
        right = context[self.radius:]
        keys = [("left", left[-n:]) for n in range(1, len(left) + 1) if all(left[-n:])]
        keys += [("right", right[:n]) for n in range(1, len(right) + 1) if all(right[:n])]
        if right and all(context):
            keys.append(("both", context))
        return keys

    def predict(self, contexts, unigram=False):
        results = []
        for context in contexts:
            probabilities = self.prior.copy()
            if not unigram:
                for key in self.keys(context):
                    counts = self.counts.get(key)
                    if counts:
                        for index, count in counts.items():
                            probabilities[index] += count / (sum(counts.values()) + self.alpha)
            results.append(probabilities / probabilities.sum())
        return np.array(results)


def run(cohort, job, config, visual=None):
    radius, mode = job["radius"], job["mode"]
    train, val = examples(cohort.train, radius, mode), examples(cohort.val, radius, mode)
    labels = [r["label"] for r in cohort.train]
    model = Ngram(radius, mode).fit(train, labels)
    classes = model.classes
    control = job.get("control", "real")
    if control == "shuffle":
        train = [train[i] for i in shuffled_indices(cohort.train, job["seed"], "script")]
        model = Ngram(radius, mode).fit(train, labels)
    if job["method"] == "transformer":
        from .neural import sequence_transformer
        scores = sequence_transformer(train, val, labels, classes, config, job["seed"])
    else:
        scores = model.predict(val, unigram=job["method"] == "unigram")
    if job.get("visual_weight", 0):
        if visual is None:
            raise ValueError("The explicitly observed-target scenario needs a visual cache")
        from sklearn.linear_model import LogisticRegression
        classifier = LogisticRegression(max_iter=300).fit(visual[0], labels)
        image = classifier.predict_proba(visual[1])
        if not np.array_equal(classifier.classes_, classes):
            raise ValueError("Class order mismatch")
        weight = job["visual_weight"]
        scores = np.exp((1 - weight) * np.log(scores + 1e-9) + weight * np.log(image + 1e-9))
        scores /= scores.sum(axis=1, keepdims=True)
    return ranked_labels(scores, classes, cohort.val, probabilities=True)
