"""Training-only sign evidence and a shared gate fitted on separate calibration questions."""
import numpy as np

from ..pg_image_library import sequence as p123
from ..pg_resnet_research import sequence as p138
from ..pg_unified import features

FORMAT = "pg-expert-gate-1"
SHRINKAGE = 4.0
PENALTY = 0.002


def _bridge(train, windows, prior):
    """Score left → candidate → right using two smoothed directed lifts over the centre prior."""
    x, y = train
    size = len(prior)
    mass = SHRINKAGE * prior
    scores = np.tile(prior, (len(windows), 1))
    for position in (p123.WIDTH - 1, p123.WIDTH):
        neighbours, index = np.unique(windows[:, position].numpy(), return_inverse=True)
        offsets = np.full(size, -1, dtype=int)
        known = neighbours >= 0
        offsets[neighbours[known]] = np.flatnonzero(known)
        edges = offsets[x[:, position].numpy()]
        keep = edges >= 0
        counts = np.zeros((len(neighbours), size))
        np.add.at(counts, (edges[keep], y.numpy()[keep]), 1)
        np.divide(counts, mass, where=mass > 0, out=counts)
        scores *= 1 + counts[index]
    return scores / scores.sum(axis=1, keepdims=True)


def statistical(reference, windows, attrs):
    """Return probabilities in the training vocabulary for P123 windows and per-gap P138 attributes."""
    x, y = reference["train"]
    size = len(reference["tokens"])
    if (not len(windows) or len(windows) != len(attrs) or any(len(a) != len(features.FIELDS) for a in attrs)
            or windows.shape[1:] != (2 * p123.WIDTH,) or x.shape != (len(y), 2 * p123.WIDTH)
            or not len(y) or y.min() < 0 or y.max() >= size or x.max() >= size or x.min() < -2
            or windows.max() >= size or windows.min() < -2
            or (x[:, p123.WIDTH-1:p123.WIDTH+1] < 0).any()):
        raise ValueError("Expected aligned P123 windows, training labels and per-question metadata")
    base = p123._controls(dict(reference, validation=(windows, None)))
    counts = base["both_counts"]
    graph = _bridge(reference["train"], windows, base["frequency"][0])
    distinct = list(dict.fromkeys(attrs))
    lookup = {a: i for i, a in enumerate(distinct)}
    factors, _ = p138.Metadata(reference).factors(features.FIELDS, distinct)
    metadata = p138._reweight(counts, factors, np.array([lookup[a] for a in attrs]))
    return dict(frequency=base["frequency"], counts=counts, graph=graph, metadata=metadata)


def _signals(scores, names):
    """Per-expert bias, confidence, margin and expected agreement with other experts."""
    if list(scores) != names or len(names) < 2 or not all(isinstance(n, str) and n for n in names):
        raise ValueError("Use the same ordered expert names for calibration and prediction")
    matrices = [np.asarray(scores[name]) for name in names]
    shape = matrices[0].shape
    if len(shape) != 2 or not shape[0] or shape[1] < 2 or any(m.shape != shape for m in matrices):
        raise ValueError("Expected aligned non-empty probability matrices")
    signals = np.ones((shape[0], len(names), 4), dtype=np.float64)
    for start in range(0, shape[0], 512):
        part = slice(start, start + 512)
        probs = np.stack([m[part] for m in matrices], axis=1).astype(np.float64, copy=False)
        if not np.isfinite(probs).all() or probs.min() < 0 or not np.allclose(probs.sum(2), 1, atol=1e-6):
            raise ValueError("Each expert must provide finite probabilities summing to one")
        others = (probs.sum(1, keepdims=True) - probs) / (len(names) - 1)
        signals[part, :, 3] = np.einsum("ijk,ijk->ij", probs, others)
        probs.partition(-2, axis=2)
        signals[part, :, 1] = probs[:, :, -1]
        signals[part, :, 2] = probs[:, :, -1] - probs[:, :, -2]
    return signals


def _weights(signals, coefficients):
    logits = np.einsum("ijk,jk->ij", signals, coefficients)
    positive = np.exp(logits - logits.max(axis=1, keepdims=True))
    return positive / positive.sum(axis=1, keepdims=True)


def _optimise(signals, correct, mass):
    """Deterministic full-batch Adam on regularised negative log mixture probability."""
    coef = np.zeros(signals.shape[1:])
    mean = variance = 0.0
    for step in range(1, 101):
        p = _weights(signals, coef)
        likelihood = (p * correct).sum(axis=1, keepdims=True)
        error = mass * p * (likelihood - correct) / (likelihood + 1e-12)
        grad = np.einsum("ij,ijk->jk", error, signals) + PENALTY * coef
        mean = .9 * mean + .1 * grad
        variance = .999 * variance + .001 * grad ** 2
        coef -= .1 * (mean / (1 - .9 ** step)) / (np.sqrt(variance / (1 - .999 ** step)) + 1e-8)
    return coef.tolist()


def fit_gate(blocks):
    """Calibrate once with equal weight per supported stream. Unseen answers cannot inform a gate."""
    names = None
    signals, answers, mass = [], [], []
    total = 0
    for scores, target in blocks:
        if names is None:
            names = list(scores)
        x = _signals(scores, names)
        y = np.asarray(target)
        if (y.shape != (len(x),) or y.dtype.kind not in "iu" or y.min() < -1
                or y.max() >= scores[names[0]].shape[1]):
            raise ValueError("Invalid calibration targets")
        total += len(y)
        ix = np.flatnonzero(y >= 0)
        correct = np.column_stack([scores[n][ix, y[ix]] for n in names]).astype(np.float64)
        supported = correct.sum(1) > 0
        if supported.any():
            answers.append(correct[supported])
            signals.append(x[ix[supported]])
            mass.append(np.full((supported.sum(), 1), 1 / supported.sum()))
    if not signals:
        raise ValueError("No supported calibration questions")
    x, correct, weights = np.concatenate(signals), np.concatenate(answers), np.concatenate(mass) / len(mass)
    return dict(format=FORMAT, experts=names, calibration_rows=total, supported_rows=len(correct),
                static=_optimise(x[:, :, :1], correct, weights), soft=_optimise(x, correct, weights))


def route(gate, scores):
    """Combine scores without answers. Stable expert order resolves tied routing weights."""
    names = gate["experts"]
    x = _signals(scores, names)
    static, soft = (np.asarray(gate[k], dtype=np.float64) for k in ("static", "soft"))
    if (gate["format"] != FORMAT or static.shape != (len(names), 1) or soft.shape != (len(names), 4)
            or not np.isfinite(static).all() or not np.isfinite(soft).all()):
        raise ValueError("Invalid saved gate")
    adaptive = _weights(x, soft)
    choices = np.argsort(-adaptive, axis=1, kind="stable")
    weights = dict(equal=np.full_like(adaptive, 1 / len(names)), static=_weights(x[:, :, :1], static), soft=adaptive)
    for method, k in (("hard", 1), ("top2", 2)):
        sparse = adaptive.copy()
        np.put_along_axis(sparse, choices[:, k:], 0, axis=1)
        weights[method] = sparse / sparse.sum(axis=1, keepdims=True)
    result = {}
    for method, w in weights.items():
        probabilities = np.zeros_like(scores[names[0]], dtype=np.float64)
        for i, name in enumerate(names):
            probabilities += w[:, i, None] * scores[name]
        result[method] = probabilities, w
    return result
