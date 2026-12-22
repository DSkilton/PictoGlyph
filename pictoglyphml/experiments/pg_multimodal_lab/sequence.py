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


def image_context(rows, vectors, radius, mode):
    """Use surrounding crop representations; the target crop is never read."""
    offsets = list(range(-radius, 0)) + (list(range(1, radius + 1)) if mode == "masked" else [])
    positions = defaultdict(dict)
    for index, row in enumerate(rows):
        seq = positions[row["sequence_id"]]
        pos = int(row["position"])
        if pos in seq:
            raise ValueError("Duplicate sequence position")
        if seq and any(rows[i]["group"] != row["group"] or rows[i]["script"] != row["script"] for i in seq.values()):
            raise ValueError("Sequence spans physical groups or scripts")
        seq[pos] = index
    out = np.zeros((len(rows), len(offsets) * (vectors.shape[1] + 1)), dtype=np.float32)
    width = vectors.shape[1] + 1
    for index, row in enumerate(rows):
        for offset_index, offset in enumerate(offsets):
            neighbour = positions[row["sequence_id"]].get(int(row["position"]) + offset)
            if neighbour is not None:
                start = offset_index * width
                out[index, start:start + width - 1] = vectors[neighbour]
                out[index, start + width - 1] = 1.
    return out


def visual_neighbour_run(cohort, job, visual):
    from sklearn.linear_model import LogisticRegression
    radius, mode = job["radius"], job["mode"]
    labels = [r["label"] for r in cohort.train]
    a = image_context(cohort.train, visual[0], radius, mode)
    b = image_context(cohort.val, visual[1], radius, mode)
    if job["control"] == "shuffle":
        a = a[shuffled_indices(cohort.train, job["seed"], "script")]
    model = LogisticRegression(max_iter=500, random_state=job["seed"]).fit(a, labels)
    probability = model.predict_proba(b)
    if job.get("text_weight", 0):
        linguistic = Ngram(radius, mode).fit(examples(cohort.train, radius, mode), labels)
        if not np.array_equal(model.classes_, linguistic.classes):
            raise ValueError("Vocabulary mismatch")
        text_prob = linguistic.predict(examples(cohort.val, radius, mode))
        weight = job["text_weight"]
        probability = np.exp((1-weight)*np.log(probability + 1e-9) + weight*np.log(text_prob + 1e-9))
        probability /= probability.sum(axis=1, keepdims=True)
    return ranked_labels(probability, model.classes_, cohort.val, probabilities=True)


def _segments(rows):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["sequence_id"]].append(index)
    segments = []
    for indices in groups.values():
        ordered = sorted(indices, key=lambda i: int(rows[i]["position"]))
        segment = []
        for i in ordered:
            if segment and int(rows[i]["position"]) != int(rows[segment[-1]]["position"]) + 1:
                if int(rows[i]["position"]) == int(rows[segment[-1]]["position"]):
                    raise ValueError("Duplicate position")
                segments.append(segment)
                segment = []
            segment.append(i)
        if segment:
            segments.append(segment)
    return segments


def _edit_distance(expected, predicted):
    prev = list(range(len(predicted) + 1))
    for i, a in enumerate(expected, 1):
        current = [i]
        for j, b in enumerate(predicted, 1):
            current.append(min(prev[j]+1, current[j-1]+1, prev[j-1]+(a != b)))
        prev = current
    return prev[-1]


def decode_run(cohort, job, visual, config):
    """Decode ordered visible crops; previous tokens are model choices, never oracle labels."""
    from sklearn.linear_model import LogisticRegression
    labels = [r["label"] for r in cohort.train]
    model = LogisticRegression(max_iter=500, random_state=job["seed"]).fit(visual[0], labels)
    radius = job["radius"]
    lm = Ngram(radius, "causal").fit(examples(cohort.train, radius, "causal"), labels)
    if not np.array_equal(model.classes_, lm.classes):
        raise ValueError("Vocabulary mismatch")
    probabilities = model.predict_proba(visual[1])
    weight = job["lm_weight"]
    beam_width = config.get("beam_width", 8)
    rows, sequences = [], []
    for segment in _segments(cohort.val):
        beam = [(0., ())]
        for i in segment:
            if weight == 0:
                k = int(np.argmax(probabilities[i]))
                beam = [(beam[0][0] + float(np.log(probabilities[i, k] + 1e-12)), beam[0][1] + (str(model.classes_[k]),))]
                continue
            expansions = []
            for score, previous in beam:
                context = ("",)*max(0, radius-len(previous)) + previous[-radius:]
                prior = lm.predict([context])[0]
                logp = np.log(probabilities[i]+1e-12) + weight*np.log(prior+1e-12)
                choice = np.argsort(-logp, kind="stable")[:beam_width]
                expansions.extend((score+float(logp[k]), previous+(str(model.classes_[k]),)) for k in choice)
            beam = sorted(expansions, reverse=True)[:beam_width]
        predicted = beam[0][1]
        expected = [cohort.val[i]["label"] for i in segment]
        sequences.append({"sequence_id": cohort.val[segment[0]]["sequence_id"], "group": cohort.val[segment[0]]["group"], "start_position": cohort.val[segment[0]]["position"], "length": len(segment), "edit_distance": _edit_distance(expected, predicted), "exact": expected == list(predicted), "expected": " ".join(expected), "predicted": " ".join(predicted)})
        for i, prediction in zip(segment, predicted, strict=True):
            row = cohort.val[i]
            rows.append({"id": row["id"], "group": row["group"], "sequence_id": row["sequence_id"], "position": row["position"], "label": row["label"], "prediction": prediction, "correct": row["label"] == prediction})
    return {"tokens": len(rows), "segments": len(sequences), "token_accuracy": float(np.mean([r["correct"] for r in rows])), "segment_exact": float(np.mean([r["exact"] for r in sequences])), "sign_error_rate": float(sum(r["edit_distance"] for r in sequences) / len(rows)), "lm_weight": weight, "beam_width": beam_width, "oracle_previous_tokens_used": False}, rows, sequences
