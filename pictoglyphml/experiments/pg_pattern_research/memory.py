"""P97. Measure transfer and retention across disjoint Linear A training tranches."""
from collections import defaultdict
from itertools import combinations
import json
from statistics import fmean

import numpy as np
import torch

from ..pg_context_learning.study import ARMS, cohort
from ..pg_extended_research.common import json_write, sha, verify
from ..pg_integrated_research.design import fingerprint
from .replication import _keys, _near

SITE = "haghia triada"
STEPS, BATCH, RATE, MIX = 48, 128, 0.05, 0.25
METHODS = ("fresh", "retrieval", "checkpoint", "both", "pooled", "frozen_parent")
SCHEMA = "sigla-centre-softmax-v1"


def _site(row):
    return str(row.get("meta", {}).get("site") or "").strip().casefold()


def _screen(train, held):
    """Isolate related parents before constructing any training or evaluation examples."""
    rows = train + held
    ids, sequences = set(), {}
    for side, batch in (("train", train), ("validation", held)):
        for row in batch:
            g, runs = row["group"], row["sequences"]
            if (row["split"] != side or not isinstance(g, str) or not g.startswith("linear-a:") or row.get("ordered") is not True
                    or not runs or any(not run for run in runs) or any(not isinstance(t, str) or not t for t in row["tokens"])
                    or [x for run in runs for x in run] != row["tokens"]):
                raise ValueError("Require ordered, disjoint SigLA development parents with intact run boundaries")
            labels = _keys(g)
            if ids & labels:
                raise ValueError("Repeated or aliased parent before memory fit")
            ids.update(labels)
            sequences[g] = tuple(row["tokens"])
    roots = {g: g for g in sequences}

    def root(g):
        while roots[g] != g:
            g = roots[g]
        return g

    for a, b in combinations(sequences, 2):
        x, y = sequences[a], sequences[b]
        if abs(len(x) - len(y)) > max(len(x), len(y)) // 5:
            continue
        if _near(x, y) or _near(x, y[::-1]):
            roots[root(b)] = root(a)
    held_families = {root(r["group"]) for r in held}
    old, new, omitted, used = [], [], {}, set()
    for row in sorted(rows, key=lambda r: (r["split"], r["group"])):
        g, site = row["group"], _site(row)
        key = root(g)
        if site in ("", "unknown", "?", "n/a", "none", "-", "uncertain") or "?" in site:
            omitted[g] = "site missing or uncertain"
        elif not any(len(run) >= 3 for run in row["sequences"]):
            omitted[g] = "no maskable position"
        elif row["split"] == "train":
            if key in held_families:
                omitted[g] = "family overlaps validation"
            elif key in used:
                omitted[g] = "same training family"
            else:
                (old if site == SITE else new).append(row)
                used.add(key)
    panels = {side: [r for r in held if r["group"] not in omitted and (_site(r) == SITE) == (side == "old")]
              for side in ("old", "new")}
    return old, new, panels, omitted


def _cases(rows):
    return [(row["group"], j, i, run[i-1], run[i+1], run[i]) for row in rows
            for j, run in enumerate(row["sequences"]) for i in range(1, len(run) - 1)]


def _batches(cases, seed):
    by_parent = defaultdict(list)
    for i, case in enumerate(cases):
        by_parent[case[0]].append(i)
    entries = list(by_parent.values())
    rng = np.random.default_rng(seed)
    picked = rng.integers(len(entries), size=STEPS * BATCH)
    return np.array([entries[j][int(rng.integers(len(entries[j])))] for j in picked]).reshape(STEPS, BATCH)


def _encode(cases, vocab, device):
    lookup = {x: i for i, x in enumerate(vocab)}
    x = torch.zeros((len(cases), 2 * len(vocab) + 1), dtype=torch.float64, device=device)
    x[:, -1] = 1
    for side in (0, 1):
        pairs = [(i, lookup[c[3+side]] + side * len(vocab)) for i, c in enumerate(cases) if c[3+side] in lookup]
        if pairs:
            r, col = zip(*pairs)
            x[list(r), list(col)] = 1
    return x


def _fit(cases, batches, device, parent=None):
    earlier = [] if parent is None else parent[0]
    vocab = earlier + sorted({t for c in cases for t in c[3:]} - set(earlier))
    indices = {x: i for i, x in enumerate(vocab)}
    n, m = len(vocab), len(earlier)
    x = _encode(cases, vocab, device)
    y = torch.tensor([indices[c[-1]] for c in cases], device=device)
    w = torch.zeros((2*n+1, n), dtype=x.dtype, device=device)
    if parent is not None:
        w[:m, :m] = parent[1][:m]
        w[n:n+m, :m] = parent[1][m:2*m]
        w[-1, :m] = parent[1][-1]
    w.requires_grad_()
    optim = torch.optim.Adam([w], lr=RATE, foreach=False)
    for ix in torch.as_tensor(batches, device=device):
        optim.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(x[ix] @ w, y[ix]).backward()
        optim.step()
    return vocab, w.detach()


def _lineage(cases):
    return fingerprint([SCHEMA, *map(repr, cases)])


def _store(path, model, lineage):
    vocab, w = model
    np.savez_compressed(path, vocabulary=vocab, weights=w.cpu().numpy(), schema=SCHEMA, lineage=lineage)
    return sha(path)


def _memory(stage, cases, model, device):
    """Freeze and reload an earlier fit and its exact-frame index with a common lineage."""
    weights, evidence = stage / "p97-parent.npz", stage / "p97-memory.json"
    lineage = _lineage(cases)
    weight_digest = _store(weights, model, lineage)
    json_write(evidence, dict(schema=SCHEMA, lineage=lineage, split="train", cases=cases))
    evidence_digest = sha(evidence)
    return _reload(stage, cases, weight_digest, evidence_digest, device)


def _reload(stage, expected, weight_digest, evidence_digest, device):
    weights, evidence = stage / "p97-parent.npz", stage / "p97-memory.json"
    verify(weights, weight_digest)
    verify(evidence, evidence_digest)
    memory = json.loads(evidence.read_bytes())
    cases = [tuple(row) for row in memory["cases"]]
    lineage = _lineage(cases)
    if (cases != expected or memory.get("schema") != SCHEMA or memory.get("split") != "train"
            or memory.get("lineage") != lineage):
        raise ValueError("Incompatible memory lineage")
    with np.load(weights, allow_pickle=False) as data:
        vocab, w = data["vocabulary"].tolist(), data["weights"]
        if (str(data["schema"]) != SCHEMA or str(data["lineage"]) != lineage
                or sorted({t for c in cases for t in c[3:]}) != vocab or w.shape != (2*len(vocab)+1, len(vocab))
                or w.dtype != np.float64 or not np.isfinite(w).all()):
            raise ValueError("Incompatible checkpoint")
    index = defaultdict(lambda: defaultdict(list))
    for parent, run, pos, left, right, answer in cases:
        index[left, right][parent].append((run, pos, answer))
    return (vocab, torch.as_tensor(w, device=device)), index


def _posterior(model, cases, labels, device):
    vocab, weights = model
    probs = (_encode(cases, vocab, device) @ weights).softmax(dim=1)
    result = np.zeros((len(cases), len(labels)))
    result[:, [labels[t] for t in vocab]] = probs.cpu().numpy()
    return result


def _predict(models, bank, cases, device):
    names = sorted({t for vocab, _ in models.values() for t in vocab})
    labels = {t: i for i, t in enumerate(names)}
    scores = {k: _posterior(model, cases, labels, device) for k, model in models.items()}
    scores["retrieval"] = scores["fresh"].copy()
    scores["both"] = scores["checkpoint"].copy()
    audit = []
    for i, (g, run, pos, left, right, answer) in enumerate(cases):
        sources = bank.get((left, right), {})
        if g in sources:
            raise ValueError("A query cannot retrieve itself")
        if sources:
            votes = np.zeros(len(names))
            for examples in sources.values():
                for _, _, t in examples:
                    votes[labels[t]] += 1 / (len(examples) * len(sources))
            for k in ("retrieval", "both"):
                scores[k][i] = (1-MIX) * scores[k][i] + MIX * votes
        predictions = {}
        for name, score in scores.items():
            best = np.flatnonzero(score[i] >= score[i].max() - 1e-12)
            predictions[name] = [names[j] for j in best]
        audit.append(dict(group=g, run=run, position=pos, context=[left, right], predictions=predictions,
                          sources=sorted(sources), target=answer))
    return audit


def _parent_scores(audit, method):
    by_parent = defaultdict(list)
    for row in audit:
        options = row["predictions"][method]
        by_parent[row["group"]].append(int(row["target"] in options) / len(options))
    return by_parent


def _contrasts(audit):
    if not audit:
        return {}
    scores = {m: [fmean(v) for v in _parent_scores(audit, m).values()] for m in METHODS}
    count = len(scores["fresh"])
    draws = np.random.default_rng(9704).integers(count, size=(1999, count))
    output = {}
    for method, control in (("checkpoint", "frozen_parent"), ("both", "checkpoint"), ("both", "fresh"), ("both", "pooled")):
        diff = np.subtract(scores[method], scores[control])
        interval = np.quantile(diff[draws].mean(axis=1), [.025, .975]).tolist() if count > 1 else None
        output[f"{method}_minus_{control}"] = dict(delta=float(diff.mean()), interval=interval,
                                                   improved=int(sum(diff > 0)), declined=int(sum(diff < 0)))
    return output


def _metrics(side, audit, old_n, new_n, blocked):
    panel = fingerprint([repr((r["group"], r["run"], r["position"], r["context"], r["target"])) for r in audit])
    for method in METHODS:
        by_parent = _parent_scores(audit, method)
        n_train = {"fresh": new_n, "frozen_parent": old_n}.get(method, new_n + old_n)
        for key in ("equal_parent_top1", "top1"):
            equal = key == "equal_parent_top1"
            values = [fmean(v) for v in by_parent.values()] if equal else [x for v in by_parent.values() for x in v]
            item = dict(dataset="linear-a-memory-" + side, metric=key, method=method, n=len(values),
                        train_n=n_train, eval_sha256=panel, value=fmean(values) if values else None, status="COMPLETE")
            if not values:
                item.update(status="BLOCKED_DATA", reason=blocked or "No eligible validation queries")
            if equal and method in ("retrieval", "checkpoint", "both", "pooled"):
                control = {"checkpoint": "frozen_parent", "both": "checkpoint"} if side == "old" else {}
                item["control"] = control.get(method, "fresh")
            yield item


def run(phase, data, arm, device, stage):
    if phase != "P97" or arm not in ARMS:
        raise ValueError("Expected a P97 memory arm")
    train, held = cohort(data, "linear-a", arm)
    old, new, panels, omitted = _screen(train, held)
    earlier, later = _cases(old), _cases(new)
    info = dict(schema=SCHEMA, arm=arm, old_site=SITE, excluded=omitted, reserved_test_evaluated=False,
                old_parents=[r["group"] for r in old], new_parents=[r["group"] for r in new],
                old_lineage=_lineage(earlier), new_lineage=_lineage(later), panels={},
                steps=STEPS, batch=BATCH, learning_rate=RATE, retrieval_weight=MIX)
    blocked = len(old) < 2 or len(new) < 2
    reason = "Need two independent training parents per domain" if blocked else None
    if not blocked:
        a, b = _batches(earlier, 9701), _batches(later, 9702)
        parent, bank = _memory(stage, earlier, _fit(earlier, a, device), device)
        mixed = np.concatenate([a, b + len(earlier)]).reshape(-1)
        pooled = np.random.default_rng(9703).permutation(mixed).reshape(2 * STEPS, BATCH)
        models = dict(frozen_parent=parent, fresh=_fit(later, b, device), checkpoint=_fit(later, b, device, parent),
                      pooled=_fit(earlier + later, pooled, device))
        for method in ("fresh", "checkpoint", "pooled"):
            _store(stage / f"p97-{method}.npz", models[method],
                   _lineage(later if method == "fresh" else earlier + later))
    rows = []
    with (stage / "p97-predictions.jsonl").open("x", encoding="utf-8") as handle:
        for side, parents in panels.items():
            audit = [] if blocked else _predict(models, bank, _cases(parents), device)
            info["panels"][side] = dict(eligible_parents=len(parents), queries=len(audit),
                                        retrieved=sum(bool(r["sources"]) for r in audit), contrasts=_contrasts(audit))
            for row in audit:
                handle.write(json.dumps(dict(row, domain=side), ensure_ascii=False, allow_nan=False) + "\n")
            rows.extend(_metrics(side, audit, len(old), len(new), reason))
    if not blocked and not all(panels.values()):
        reason = "No eligible validation queries in at least one domain"
    info.update(status="BLOCKED_DATA" if reason else "COMPLETE", reason=reason,
                artifacts={p.name: sha(p) for p in stage.glob("p97-*")})
    json_write(stage / "p97.json", info)
    return rows
