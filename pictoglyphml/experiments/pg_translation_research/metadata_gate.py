"""P41. Cross-fit text and catalogue votes on training groups before weighting them."""

import json
from hashlib import sha256
from random import Random
from statistics import fmean

import numpy as np
import torch

from ..pg_canopus_transfer.evaluate import rank
from ..pg_contextual_research.comparisons import write_records
from . import context


EXPERTS = ("text_only", "metadata_only")
GATES = ("constant", "adaptive", "rotated_gate")
FEATURES = ("text_length", *context.FIELDS, "text_spread", "metadata_spread", "text_gap", "metadata_gap")


def _inputs(train, greek, profiles, candidates, device):
    scores, _ = context._scores(train, greek, profiles, candidates, device)
    raw = np.stack([scores[key] for key in EXPERTS], axis=-1)
    spread = raw.std(axis=1)
    scaled = (raw - raw.mean(axis=1, keepdims=True)) / np.maximum(spread[:, None, :], .02)
    gap = np.diff(np.sort(scaled, axis=1)[:, -2:], axis=1)[:, 0, :]
    known = {key: {r[4][key] for r in train} - {""} for key in context.FIELDS}
    support = [[p[k] in known[k] for k in context.FIELDS] for p in profiles]
    features = np.column_stack((np.log1p(list(map(len, greek))), support, spread, gap))
    return scaled, features


def _folds(train):
    groups = sorted({r[0] for r in train})
    Random(4117).shuffle(groups)
    for i in range(3):
        held = set(groups[i::3])
        yield [r for r in train if r[0] not in held], [r for r in train if r[0] in held]


def _fit(folds, device):
    """Fit three binary gates together with one intercept per gate."""
    audit, batches = [], []
    for fit, held in folds:
        candidates = sorted({r[3] for r in held})
        matrix, x = _inputs(fit, [r[2] for r in held], [r[4] for r in held], candidates, device)
        index = {s: i for i, s in enumerate(candidates)}
        truth = torch.tensor([index[r[3]] for r in held], device=device)
        targets = torch.stack((truth, truth, (truth + 1) % len(candidates)))
        batches.append((torch.as_tensor(matrix, device=device), torch.as_tensor(x, device=device), targets))
        audit.append(dict(fit=sorted({r[0] for r in fit}), calibration=sorted({r[0] for r in held}),
                          queries=len(held), candidates=len(candidates)))

    features = torch.cat([x for _, x, _ in batches])
    mean = features.mean(dim=0)
    scale = features.std(dim=0, unbiased=False).clamp(min=.01)
    mask = features.new_ones((len(GATES), features.shape[1]))
    mask[0] = 0
    coefficients = torch.zeros_like(mask, requires_grad=True)
    bias = features.new_zeros((len(GATES), 1), requires_grad=True)
    optimizer = torch.optim.Adam([coefficients, bias], lr=.05)
    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        loss = .01 * (coefficients.square().sum() + bias.square().sum())
        for matrix, x, truth in batches:
            normal = ((x - mean) / scale).clamp(-4, 4)
            weight = torch.sigmoid((coefficients * mask) @ normal.T + bias)
            logits = matrix[:, :, 1] + weight[:, :, None] * (matrix[:, :, 0] - matrix[:, :, 1])
            loss = loss + torch.nn.functional.cross_entropy(logits.flatten(0, 1), truth.flatten(), reduction="sum") / len(features)
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss).item():
        raise ValueError("Nonfinite P41 translation gate")
    return dict(folds=audit, features=FEATURES, gates=GATES, mean=mean.tolist(), scale=scale.tolist(),
                coefficients=coefficients.detach().tolist(), bias=bias.detach().tolist())


def _weights(model, x):
    normal = np.clip((x - model["mean"]) / model["scale"], -4, 4)
    logits = np.asarray(model["coefficients"]) @ normal.T + model["bias"]
    fixed = {"text_only": np.ones(len(x)), "metadata_only": np.zeros(len(x)), "equal": np.full(len(x), .5)}
    return {**fixed, **dict(zip(GATES, 1 / (1 + np.exp(-logits)), strict=True))}


def _language(lang, train, held, device, output):
    if {r[0] for r in train} & {r[0] for r in held}:
        raise ValueError("Shared calibration and validation groups")
    candidates = sorted({r[3] for r in held})
    digest = sha256(json.dumps([held, candidates], sort_keys=True).encode()).hexdigest()
    info = dict(dataset=f"sicily-greek-{context.LANGUAGES[lang]}", train_n=len(train), n=len(held), eval_sha256=digest)
    folds = list(_folds(train))
    if len(candidates) < 2 or any(len({r[3] for r in side}) < 2 for pair in folds for side in pair):
        return [dict(info, method="adaptive", metric="mrr", value=None, status="BLOCKED_DATA",
                     reason="Need distinct translations in every training fold and validation.")]
    model = _fit(folds, device)
    scores, x = _inputs(train, [r[2] for r in held], [r[4] for r in held], candidates, device)
    weights = _weights(model, x)
    index = {words: i for i, words in enumerate(candidates)}
    cases = []
    for i, (group, identity, _, words, _) in enumerate(held):
        answer = index[words]
        methods = {}
        for name, w in weights.items():
            vote = scores[i] @ [w[i], 1 - w[i]]
            winners = np.flatnonzero(np.isclose(vote, vote.max(), atol=1e-12, rtol=0))
            methods[name] = dict(text_weight=float(w[i]), metadata_weight=float(1 - w[i]), winners=winners.tolist(),
                                 **rank(vote, answer))
        cases.append(dict(group=group, identity=identity, answer=answer, features=x[i].tolist(), methods=methods))
    write_records(output / f"gate-{lang}-fit.jsonl", [dict(model, candidates=candidates)])
    write_records(output / f"gate-{lang}-decisions.jsonl", cases)
    return [dict(info, method=name, metric=metric, value=fmean(c["methods"][name][key] for c in cases))
            for name in weights for key, metric in (("rr", "mrr"), ("top1", "top1"))]


def run(data, arm, device, output):
    fit, held = context.panels(data, arm)
    return [row for lang in context.LANGUAGES
            for row in _language(lang, fit.get(lang, []), held.get(lang, []), device, output)]
