"""P31. Train on paired Rosetta sections and rank previously unseen Canopus passages."""

from dataclasses import replace
import hashlib
import json
from statistics import fmean

import numpy as np

from ..pg_canopus_transfer import diagnostics, evaluate, model
from ..pg_rosetta_research import align
from ..pg_rosetta_research.study import csv_file, save

SEED = 17
EPOCHS = 80
TEMPERATURE = 0.1


def _counts(documents, vocab):
    matrix = np.zeros((len(documents), len(vocab)), dtype=np.float32)
    for row, document in zip(matrix, documents):
        for word in document:
            if word in vocab:
                row[vocab[word]] += 1
    return matrix


def _features(training, sections, language):
    words = training.forms[language]
    docs = [tuple(words[w] for w in training.texts[language][i]) for i in sections]
    vocab = {word: j for j, word in enumerate(sorted({w for doc in docs for w in doc}))}
    counts = _counts(docs, vocab)
    idf = (1 + np.log((1 + len(docs)) / (1 + (counts > 0).sum(0)))).astype(np.float32)
    lookup = model.Lookup([w for doc in docs for w in doc], language)

    def transform(matrix):
        vectors = np.log1p(matrix) * idf
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)

    def encode(unseen):
        encoded = _counts([lookup.map(doc) for doc in unseen], vocab)
        return transform(encoded), dict(tokens=sum(map(len, unseen)), mapped=int(encoded.sum()),
                                        unsupported_passages=int((encoded.sum(1) == 0).sum()))

    return transform(counts), encode


def _fit(left, right, permutation, device):
    """Two bias-free towers. Unknown-only passages yield a zero vector and tie on cosine."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        towers = nn.ModuleList(nn.Sequential(nn.Linear(x.shape[1], 64, bias=False), nn.Tanh(),
                                             nn.Linear(64, 32, bias=False)) for x in (left, right))
    towers.to(device)
    optimizer = torch.optim.AdamW(towers.parameters(), lr=0.005)
    x = torch.as_tensor(left, device=device)
    y = torch.as_tensor(right[permutation], device=device)
    targets = torch.arange(len(left), device=device)

    def cosine(a, b):
        return F.normalize(towers[0](a), dim=1) @ F.normalize(towers[1](b), dim=1).T

    for step in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        logits = cosine(x, y) / TEMPERATURE
        loss = (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2
        if step == 0:
            initial = loss.item()
        loss.backward()
        optimizer.step()
    towers.eval().requires_grad_(False)
    with torch.no_grad():
        scores = cosine(x, y) / TEMPERATURE
        final = ((F.cross_entropy(scores, targets) + F.cross_entropy(scores.T, targets)) / 2).item()
    if not np.isfinite([initial, final]).all():
        raise ValueError("Nonfinite P31 loss")
    weights = hashlib.sha256()
    for w in towers.parameters():
        weights.update(w.cpu().numpy().astype("<f4").tobytes())

    @torch.inference_mode()
    def predict(a, b):
        return cosine(torch.as_tensor(a, device=device), torch.as_tensor(b, device=device)).cpu().numpy()

    return predict, dict(initial_loss=initial, final_loss=final, weights_sha256=weights.hexdigest())


def _score(direction, query_ids, candidate_ids, scores, overlap, stamp, train_n):
    """Score after inference. Keep all 40 targets even in the low-overlap diagnostic."""
    summaries, details = [], []
    for method, matrix in scores.items():
        results = []
        for q, line in zip(query_ids, matrix, strict=True):
            rank = evaluate.rank(line, candidate_ids.index(q))
            top = np.flatnonzero(np.isclose(line, line.max(), rtol=0, atol=1e-12))
            results.append(dict(direction=direction, method=method, query=q,
                                first_choices=" ".join(sorted(candidate_ids[i] for i in top)),
                                shared_four=max(overlap[q].values()) >= 4, **rank))
        details.extend(results)
        for suffix, rows in (("", results), ("-low-overlap", [r for r in results if not r["shared_four"]])):
            if not rows:
                continue
            fingerprint = hashlib.sha256(json.dumps([stamp, direction, [r["query"] for r in rows]]).encode()).hexdigest()
            for metric, field in (("top1", "top1"), ("top3", "top3"), ("mrr", "rr")):
                summaries.append(dict(dataset="canopus-" + direction + suffix, method=method, metric=metric,
                                      value=fmean(r[field] for r in rows), n=len(rows), eval_sha256=fingerprint,
                                      train_n=train_n))
    return summaries, details


def run(training, clauses, arm, device, output):
    if arm not in align.ARMS:
        raise ValueError("Invalid Rosetta training arm")
    common = sorted(training.texts["D"].keys() & training.texts["G"].keys())
    if len(common) != 46 or len(clauses) != 40 or len({c.key for c in clauses}) != 40:
        raise ValueError("Expected 46 paired Rosetta sections and 40 distinct Canopus queries")
    if any(not c.demotic or not c.greek.get("kom") for c in clauses):
        raise ValueError("Empty Canopus passage")
    unlinked = replace(training, gold={})
    priors = {d: model.fit(unlinked, d, arm) for d in ("DG", "GD")}
    sections = priors["DG"].train
    shifted, = priors["DG"].shift
    if priors["GD"].train != sections or any(a == b for a, b in zip(sections, shifted, strict=True)):
        raise ValueError("Mismatched sections or invalid shuffle")
    d, encode_d = _features(training, sections, "D")
    g, encode_g = _features(training, sections, "G")
    paired, fit = _fit(d, g, list(range(len(sections))), device)
    deranged, control = _fit(d, g, [sections.index(i) for i in shifted], device)

    di, demotic = evaluate.candidates({c.key: c.demotic for c in clauses}, 142)
    gi, greek = evaluate.candidates({c.key: c.greek["kom"] for c in clauses}, 881)
    x, dc = encode_d(demotic)
    y, gc = encode_g(greek)
    neural, shuffled = paired(x, y), deranged(x, y)
    outputs = {}
    for direction, left, right in (("DG", demotic, greek), ("GD", greek, demotic)):
        previous, _ = evaluate.predict(priors[direction], left, right)
        scores = {method: previous[method] for method in ("length", "lexical", "combined", "shuffled")}
        for method, matrix in (("neural", neural), ("neural_shuffled", shuffled)):
            scores[method] = matrix if direction == "DG" else matrix.T
            scores[method + "_length"] = scores[method] + scores["length"]
        outputs[direction] = dict(chance=np.zeros_like(neural), **scores)

    overlap = diagnostics.shared_runs(training, common, clauses)
    stamp = hashlib.sha256(json.dumps([di, demotic, gi, greek]).encode()).hexdigest()
    rows, details = [], []
    for direction, queries, candidates in (("DG", di, gi), ("GD", gi, di)):
        summary, predictions = _score(direction, queries, candidates, outputs[direction], overlap, stamp, len(sections))
        rows.extend(summary)
        details.extend(predictions)
    csv_file(output / "passages.csv", details)
    save(output / "alignment.json", dict(sections=sections, deranged_targets=shifted,
                                         baseline_sha256={k: v.fingerprint for k, v in priors.items()},
                                         seed=SEED, epochs=EPOCHS, temperature=TEMPERATURE,
                                         paired=fit, deranged=control, coverage={"D": dc, "G": gc},
                                         overlap_against_all_rosetta=overlap, candidates=40,
                                         proposed_links_verified=False, reserved_test_evaluated=False))
    return rows
