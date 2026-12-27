"""P41. Learn how to combine four word-level signals on Rosetta alone."""
from statistics import fmean

import numpy as np
import torch

from ..pg_canopus_transfer import evaluate, model
from ..pg_context_learning import roles
from ..pg_rosetta_research import align
from ..pg_rosetta_research.study import save
from .words import canopus_panel

SIGNALS = ("position", "subword", "links", "neighbours")


def _features(links, queries, device):
    """Each query comprises a complete source, complete target and source offset only."""
    if not queries or not links:
        raise ValueError("No examples for the word gate")
    left = list(dict.fromkeys(w for x, _, _ in queries for w in x))
    right = list(dict.fromkeys(w for _, y, _ in queries for w in y))
    i = {w: k for k, w in enumerate(left)}
    j = {w: k for k, w in enumerate(right)}
    values, valid = roles._projections(links, (left, right), device, False)
    counts = np.zeros(values.shape)
    for a, b in links:
        if a in i and b in j:
            counts[i[a], j[b]] += 1
    values = np.where(valid, values, 0.)
    result = []
    for x, y, q in queries:
        if not 0 <= q < len(x) or not y:
            raise ValueError("Invalid word gate query")
        u, v = i[x[q]], [j[t] for t in y]
        adjacent = np.zeros(len(y))
        support = np.zeros(len(y))
        for d in (-1, 1):
            if 0 <= q + d < len(x):
                dest = slice(0, -1) if d == 1 else slice(1, None)
                src = slice(1, None) if d == 1 else slice(0, -1)
                adjacent[dest] += values[i[x[q+d]], v[src]]
                support[dest] += valid[i[x[q+d]], v[src]]
        position = -5 * align.relative_distance(len(x), len(y))[q]
        signal = np.column_stack((position, values[u, v], np.log1p(counts[u, v]), adjacent / np.maximum(1, support)))
        spread = signal.std(axis=0)
        gaps = np.diff(np.sort(signal, axis=0)[-2:], axis=0)[0] if len(y) > 1 else np.zeros(len(SIGNALS))
        reliability = np.r_[np.log1p(spread), np.log1p(gaps), valid[u, v].mean(), (counts[u, v] > 0).any()]
        scaled = (signal - signal.mean(axis=0)) / np.maximum(spread, .25)
        result.append((scaled, reliability))
    return result


def _calibration(corpus, direction, sections, device):
    """Cross-fit each base scorer on two thirds of the selected Rosetta sections."""
    samples, audit = [], []
    for fold in range(align.FOLDS):
        fit, held = align.partition(sections, fold, "full")
        if set(fit).intersection(held):
            raise ValueError("Shared fitting and calibration sections")
        links = roles._links(corpus, direction, fit)
        queries, answers = [], []
        for k in held:
            x, y = [tuple(model.normalise(corpus.forms[s][i], s) for i in corpus.texts[s][k]) for s in direction]
            for i, targets in sorted(corpus.gold.get((*direction, k), {}).items()):
                if targets and len(y) > 1:
                    queries.append((x, y, i))
                    answers.append(sorted(targets))
        features = _features(links, queries, device)
        samples.extend((matrix, vector, answer) for (matrix, vector), answer in zip(features, answers, strict=True))
        audit.append(dict(fit=fit, calibration=held, n=len(features), fitting_links=len(links)))
    return samples, audit


def _learn(samples, device, adaptive, rotate=False):
    """Minimise the mean negative log probability assigned to any linked target."""
    n = len(samples)
    width = max(len(x) for x, _, _ in samples)
    scores = np.zeros((n, width, len(SIGNALS)), dtype=np.float32)
    mask = np.zeros((n, width), dtype=bool)
    positive = np.zeros_like(mask)
    for k, (x, _, labels) in enumerate(samples):
        if not labels or min(labels) < 0 or max(labels) >= len(x):
            raise ValueError("Invalid calibration targets")
        scores[k, :len(x)] = x
        mask[k, :len(x)] = True
        for j in labels:
            positive[k, (j + 1) % len(x) if rotate else j] = True
    x, valid, answers = [torch.as_tensor(t, device=device) for t in (scores, mask, positive)]
    predictors = torch.as_tensor(np.stack([v for _, v, _ in samples]), dtype=torch.float32, device=device)
    centre = predictors.mean(dim=0)
    scale = predictors.std(dim=0, unbiased=False).clamp(min=.1)
    inputs = ((predictors - centre) / scale).clamp(-4, 4)
    bias = torch.zeros(len(SIGNALS), device=device, requires_grad=True)
    coef = torch.zeros(inputs.shape[1], len(SIGNALS), device=device, requires_grad=adaptive)
    optimiser = torch.optim.Adam([bias, coef] if adaptive else [bias], lr=.04)
    for _ in range(80):
        optimiser.zero_grad(set_to_none=True)
        weights = torch.softmax(inputs @ coef + bias, dim=1)
        votes = 2 * (x * weights[:, None, :]).sum(dim=2)
        def total(allowed):
            return torch.logsumexp(votes.masked_fill(~allowed, -torch.inf), dim=1)
        loss = (total(valid) - total(answers)).mean() + .01 * (coef.square().sum() + bias.square().sum())
        loss.backward()
        optimiser.step()
    if not torch.isfinite(loss).item():
        raise ValueError("Nonfinite gate fit")
    return {k: v.detach().cpu().numpy() for k, v in dict(centre=centre, scale=scale, bias=bias, coef=coef).items()}


def _predict(matrix, vector, models):
    weights = {"equal": np.full(len(SIGNALS), 1 / len(SIGNALS))}
    for key, gate in models.items():
        x = np.clip((vector - gate["centre"]) / gate["scale"], -4, 4)
        logits = x @ gate["coef"] + gate["bias"]
        w = np.exp(logits - logits.max())
        weights[key] = w / w.sum()
    scores = {name: matrix[:, k] for k, name in enumerate(SIGNALS)}
    scores.update({name: matrix @ w for name, w in weights.items()})
    for k, name in enumerate(SIGNALS):
        reduced = weights["adaptive"].copy()
        reduced[k] = 0
        scores["without_" + name] = matrix @ reduced
    return scores, weights


def _direction(corpus, clauses, panel, arm, device, direction):
    sections = model.fit(corpus, direction, arm, repeats=0).train
    samples, folds = _calibration(corpus, direction, sections, device)
    models = {"constant": _learn(samples, device, False), "adaptive": _learn(samples, device, True),
              "rotated_gate": _learn(samples, device, True, True)}
    probes = roles._probes(clauses, panel, direction)
    queries = [(tuple(model.normalise(t, direction[0]) for t in x),
                tuple(model.normalise(t, direction[1]) for t in y), i) for x, y, i, _ in probes]
    evidence = _features(roles._links(corpus, direction, sections), queries, device)
    details, results = [], []
    for spec, probe, (matrix, vector) in zip(panel, probes, evidence, strict=True):
        scores, weights = _predict(matrix, vector, models)
        votes = {}
        for key, line in scores.items():
            winners = np.flatnonzero(np.isclose(line, line.max(), atol=1e-12, rtol=0)).tolist()
            votes[key] = dict(winners=winners, **evaluate.rank(line, probe[3]))
        details.append(dict(direction=direction, passage=spec["id"], panel=spec["panel"], source=probe[2],
                            expected=probe[3], methods=votes, signals=SIGNALS, scaled_candidates=matrix.tolist(),
                            weights={k: w.tolist() for k, w in weights.items()}))
    for name, categories in {"all": {"original", "direct", "contextual"}, "original": {"original"},
                             "new": {"direct", "contextual"}}.items():
        chosen = [i for i, item in enumerate(panel) if item["panel"] in categories]
        stamp = roles._digest([direction, [(panel[i]["id"], probes[i]) for i in chosen]])
        for method in details[0]["methods"]:
            for metric in ("top1", "top3"):
                results.append(dict(dataset=f"canopus-{name}-{direction}", n=len(chosen), method=method, metric=metric,
                                    train_n=len(sections), eval_sha256=stamp, calibration_queries=len(samples),
                                    value=fmean(details[i]["methods"][method][metric] for i in chosen)))
    parameters = {name: {k: v.tolist() for k, v in gate.items()} for name, gate in models.items()}
    return results, details, dict(sections=sections, folds=folds, parameters=parameters)


def p41(data, arm, device, output):
    if arm not in align.ARMS:
        raise ValueError("Unknown gate arm")
    panel = canopus_panel(data["canopus"])
    metrics, records, audit = [], [], {}
    for direction in ("DG", "GD"):
        rows, cases, audit[direction] = _direction(data["rosetta"], data["canopus"], panel, arm, device, direction)
        metrics.extend(rows)
        records.extend(cases)
    save(output / "training.json", audit)
    roles._write(output / "weights.jsonl", records)
    return metrics
