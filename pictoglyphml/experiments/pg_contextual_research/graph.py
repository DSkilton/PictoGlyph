"""Inductive relation prediction. Training artefacts alone define the graph and its decoders."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


def _blocked(reason, **context):
    return dict(status="BLOCKED_DATA", reason=reason, **context)


def _summary(tasks):
    completed = sum(t["status"] == "COMPLETE" for t in tasks)
    status = "COMPLETE" if completed and completed == len(tasks) else "PARTIAL" if completed else "BLOCKED_DATA"
    return dict(status=status, tasks=tasks, completed=completed, evaluation_unit="held-out group")


def _comparison(metric, model, prior, shuffled, rng, higher=True):
    model, prior = np.asarray(model), np.asarray(prior)
    gain = (model - prior) * (1 if higher else -1)
    bounds = None
    if len(gain) >= 5:
        boot = [rng.choice(gain, len(gain)).mean() for _ in range(1000)]
        bounds = np.quantile(boot, [.025, .975]).tolist()
    return dict(metric=metric, model=float(model.mean()), prior=float(prior.mean()), shuffled=float(np.mean(shuffled)),
                gain_vs_prior=float(gain.mean()), paired_group_bootstrap_95pct=bounds)


def _matrix(bags, vocab):
    indices, data, offsets = [], [], [0]
    for bag in bags:
        for sign in sorted(bag.keys() & vocab.keys()):
            indices.append(vocab[sign])
            data.append(np.log1p(bag[sign]))
        offsets.append(len(indices))
    return normalize(csr_matrix((data, indices, offsets), shape=(len(bags), len(vocab)), dtype=float))


def _fit(matrix, seed):
    rank = min(32, min(matrix.shape) // 2)
    return TruncatedSVD(n_components=rank, random_state=seed, n_iter=10).fit(matrix).components_.T


def _shuffle(matrix, rng):
    """Break co-occurrence while preserving each sign's training group support."""
    shuffled = matrix.tocsc(copy=True)
    for start, end in zip(shuffled.indptr[:-1], shuffled.indptr[1:]):
        shuffled.indices[start:end] = rng.choice(matrix.shape[0], end - start, replace=False)
    shuffled.has_sorted_indices = False
    shuffled.sort_indices()
    return normalize(shuffled.tocsr())


def _links(validation, bags, features, vocab, support, factors, null_factors, rng, stream):
    counts = np.asarray([support[t] for t in vocab], dtype=float)
    signs = list(vocab)
    groups, total, known, covered, trivial = [], 0, 0, 0, 0
    harmonics = np.r_[0., np.cumsum(1 / np.arange(1, len(vocab) + 1))]
    for row, bag, x in zip(validation, bags, features, strict=True):
        if len(bag) < 2:
            continue
        mask = np.ones(len(vocab), dtype=bool)
        mask[x.indices] = False
        if not mask.any():
            trivial += 1
            continue
        types = sorted(bag)
        targets = rng.choice(types, min(64, len(types)), replace=False)
        weights = np.log1p([bag[signs[i]] for i in x.indices])
        scores = []
        for sign in targets:
            total += 1
            if sign not in vocab:
                stream.write(json.dumps(dict(group=row["group"], relation="contains", truth=str(sign), prediction=None,
                                             reason="outside training vocabulary", expected_rr=0.)) + "\n")
                scores.append((0., 0., 0.))
                continue
            known += 1
            target = vocab[sign]
            mask[target] = True
            left = x.indices[x.indices != target]
            covered += bool(len(left))
            model_scores = []
            values = weights[x.indices != target]
            for f in (factors, null_factors):
                model_scores.append((values @ f[left]) @ f.T if len(left) else counts)
            rr = []
            for score in (*model_scores, counts):
                gap = score[mask] - score[target]
                ahead, ties = int((gap > 1e-10).sum()), int((abs(gap) <= 1e-10).sum())
                rr.append((harmonics[ahead + ties] - harmonics[ahead]) / ties)
            scores.append(rr)
            prediction = int(np.argmax(np.where(mask, model_scores[0], -np.inf)))
            stream.write(json.dumps(dict(group=row["group"], relation="contains", truth=str(sign),
                                         prediction=signs[prediction], train_groups=int(counts[prediction]),
                                         prior_fallback=not len(left), expected_rr=float(rr[0]))) + "\n")
            mask[target] = False
        groups.append(np.mean(scores, axis=0))
    if len(groups) < 2 or not covered:
        return _blocked("Need two multi-sign validation groups with alternative candidates and a supported query with context.",
                        groups_without_alternatives=trivial)
    model, shuffled, prior = np.asarray(groups).T
    return dict(status="COMPLETE", validation_groups=len(groups), queries=total, supported_queries=known,
                supported_with_context=covered, groups_without_alternatives=trivial,
                **_comparison("group_macro_MRR", model, prior, shuffled, rng))


def _edge(task, train, validation, h, q, rng, stream, params, key):
    is_date = task == "date"
    labels = [(r["date_min"], r["date_max"]) if is_date else r["region"] for r in train + validation]
    support = Counter(labels[:len(train)])
    classes = sorted(x for x in support if is_date or support[x] >= 2)
    if len(train) < 4 or len(validation) < 2 or len(classes) < 2:
        return _blocked("Need four labelled train groups, two validation groups and two train targets. Each region needs two train groups.")
    known = np.linalg.norm(q, axis=1) > 1e-10
    if known.sum() < 2:
        return _blocked("Need two held-out groups with usable training signs.")
    truth = np.asarray(labels[len(train):])
    if is_date:
        y = np.mean(labels[:len(train)], axis=1)
        if np.any(truth[:, 0] > truth[:, 1]) or any(a > b for a, b in labels[:len(train)]):
            raise ValueError("Reversed date range")
        if len(set(y)) < 2:
            return _blocked("Training date intervals all have the same midpoint.")
        prior = float(np.median(np.asarray(labels[:len(train)])))
        metric = "mean_years_outside_recorded_interval"
    else:
        indices = {c: i for i, c in enumerate(classes)}
        include = [i for i in range(len(train)) if labels[i] in indices]
        h, train = h[include], [train[i] for i in include]
        y = np.eye(len(classes))[[indices[labels[i]] for i in include]]
        prior = classes[int(y.sum(axis=0).argmax())]
        metric = "top1"
        params[key + "_classes"] = np.asarray(classes)
    centre = h.mean(axis=0)
    x = h - centre
    inverse = np.linalg.solve(x.T @ x + .1 * np.eye(x.shape[1]), x.T)
    params[key + "_centre"] = centre
    params[key + "_mean"] = y.mean(axis=0)
    params[key + "_weights"] = inverse @ (y - y.mean(axis=0))

    def predict(targets):
        mean = targets.mean(axis=0)
        values = (q - centre) @ (inverse @ (targets - mean)) + mean
        chosen = values if is_date else np.asarray(classes)[values.argmax(axis=1)]
        return np.where(known, chosen, prior)

    def score(guess):
        if is_date:
            return np.maximum(0., np.maximum(truth[:, 0] - guess, guess - truth[:, 1]))
        return (guess == truth).astype(float)

    guessed = predict(y)
    shuffled = [score(predict(rng.permutation(y))).mean() for _ in range(32)]
    comparison = _comparison(metric, score(guessed), score(prior), shuffled, rng, higher=not is_date)
    for i, row in enumerate(validation):
        neighbours = np.argsort(-(h @ q[i]), kind="stable")[:3] if known[i] else []
        record = dict(group=row["group"], relation=task, truth=truth[i].tolist(), prediction=guessed[i].item(),
                      prior=prior, prior_fallback=not bool(known[i]), references=[train[j]["group"] for j in neighbours])
        stream.write(json.dumps(record) + "\n")
    if is_date:
        comparison.update(midpoint_mae=float(np.abs(guessed - truth.mean(axis=1)).mean()),
                          mean_interval_width=float(np.mean(truth[:, 1] - truth[:, 0])))
    else:
        comparison.update(supported_validation=int(np.isin(truth, classes).sum()), region_train_support={k: support[k] for k in classes})
    return dict(status="COMPLETE", fitted_groups=len(train), sign_coverage=float(known.mean()), prior_value=prior,
                weights_prefix=key, **comparison)


def run(rows, output: Path, seed: int):
    """Train a separate graph per script. Validation labels only enter scoring."""
    if any(r["split"] not in ("train", "validation") for r in rows):
        raise ValueError("Expected development partitions only")
    if len({r["group"] for r in rows}) != len(rows):
        raise ValueError("Each independent group must occur once")
    p6, p7 = [], []
    with (output / "graph-links.jsonl").open("w", encoding="utf8") as edges, (output / "graph-predictions.jsonl").open("w", encoding="utf8") as predictions:
        for graph_no, script in enumerate(sorted({r["script"] for r in rows})):
            rng = np.random.default_rng(seed)
            members = sorted((r for r in rows if r["script"] == script), key=lambda r: r["group"])
            train, validation = ([r for r in members if r["split"] == s] for s in ("train", "validation"))
            bags = [Counter(r["tokens"]) for r in train + validation]
            support = Counter(t for bag in bags[:len(train)] for t in bag)
            signs = sorted((t for t in support if support[t] >= 2), key=lambda t: (-support[t], t))[:8192]
            vocab = {t: i for i, t in enumerate(signs)}
            for r, bag in zip(train, bags[:len(train)], strict=True):
                edges.write(json.dumps(dict(group=r["group"], script=script, contains=bag,
                                            date=[r["date_min"], r["date_max"]], date_basis=r["date_basis"],
                                            region=r["region"], region_basis=r.get("region_basis", ""), source=r["source"])) + "\n")
            if len(train) < 4 or len(validation) < 2 or len(signs) < 3:
                reason = "Need four train groups, two held-out groups and three signs recurring across train groups."
                p6.append(_blocked(reason, script=script, train_groups=len(train), validation_groups=len(validation)))
                p7.append(_blocked(reason, script=script))
                continue
            matrix = _matrix(bags, vocab)
            adjacency = matrix[:len(train)]
            factors = _fit(adjacency, seed)
            null = _fit(_shuffle(adjacency, rng), seed)
            links = _links(validation, bags[len(train):], matrix[len(train):], vocab, support, factors, null, rng, predictions)
            filename = f"graph-{graph_no}.npz"
            p6.append(dict(script=script, train_groups=len(train), vocabulary=len(signs), rank=factors.shape[1],
                           factors=filename, **links))
            params = dict(signs=np.asarray(signs), factors=factors)
            latent = matrix @ factors
            for task in ("date", "region"):
                def basis(row):
                    if task == "date":
                        if row["date_min"] is not None and row["date_max"] is not None:
                            return row["date_basis"] or ""
                        return ""
                    return (row.get("region_basis") or "recorded_region") if row["region"] else ""

                bases = [basis(r) for r in train + validation]
                if not any(bases):
                    p7.append(_blocked("No documented targets.", script=script, relation=task))
                for number, name in enumerate(sorted(set(bases) - {""})):
                    ids = [i for i, b in enumerate(bases) if b == name]
                    a = [i for i in ids if i < len(train)]
                    b = [i for i in ids if i >= len(train)]
                    result = _edge(task, [train[i] for i in a], [validation[i-len(train)] for i in b], latent[a], latent[b],
                                   rng, predictions, params, f"{task}_{number}")
                    p7.append(dict(script=script, relation=task, basis=name, train_groups=len(a), validation_groups=len(b),
                                   factors=filename, **result))
            np.savez_compressed(output / filename, **params)
    return dict(P6=dict(_summary(p6), model="Low-rank sign incidence graph", prior="Training group frequency",
                        controls="Shuffle sign incidence within training columns. Every occurrence of the queried type is hidden."),
                P7=dict(_summary(p7), model="Ridge relation heads on training sign graph embeddings",
                        controls="Training median interval endpoint or majority region and 32 training-label shuffles",
                        caveat="Exploratory group estimates. Recorded context can reflect scribes, content or collection bias. No sign-origin inference."))
