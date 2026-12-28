"""P112 and P114. Directed sign prediction and transfer from training graphs."""
from collections import Counter
import json
from statistics import fmean

import numpy as np
import torch
from torch import nn

from ..pg_extended_research.common import json_write, sha, verify
from ..pg_integrated_research.design import fingerprint
from ..pg_rosetta_research.align import ARMS
from .panels import split

SCRIPTS = ("linear-a", "linear-b", "indus", "coptic", "egyptian-tomb-texts", "cuneiform")
SEED, WIDTH, STEPS, RATE = 11201, 24, 40, .03
WALKS, LENGTH, WINDOW, RETURN_P, OUTWARD_Q = 8, 8, 2, .5, 2.
SCHEMA = "directed-sign-memory-v1"
SITE = "haghia triada"
SUPPORT = 2
ENCODERS = ("node2vec", "rgcn", "gat")
TRANSFER = ("frozen", "fresh", "cumulative", "shuffled", "pooled", "pooled_neighbours")


def _validate(rows, side):
    seen = set()
    for row in rows:
        group, runs = row["group"], row["sequences"]
        if (row["split"] != side or group in seen or not group or row.get("ordered", True) is not True
                or not runs or any(not isinstance(run, list) or not run for run in runs)
                or any(not isinstance(x, str) or not x for run in runs for x in run)):
            raise ValueError("Expected separate, ordered development parents and intact sign runs")
        seen.add(group)
    return seen


def _cases(rows):
    return [(r["group"], j, i, seq[i-1], seq[i]) for r in sorted(rows, key=lambda x: x["group"])
            for j, seq in enumerate(r["sequences"]) for i in range(1, len(seq))]


def _state(rows):
    groups = _validate(rows, "train")
    edges, parents = Counter(), Counter()
    for row in rows:
        pairs = Counter((x, y) for run in row["sequences"] for x, y in zip(run, run[1:]))
        edges.update(pairs)
        parents.update(pairs.keys())
    return dict(split="train", groups=sorted(groups), lineage=fingerprint(map(repr, _cases(rows))),
                edges=[[x, y, n, parents[x, y]] for (x, y), n in sorted(edges.items())])


def _counts(state, support=1):
    if state["split"] != "train":
        raise ValueError("Only training edges can enter the graph")
    return Counter({(x, y): n for x, y, n, parents in state["edges"] if parents >= support})


def load_memory(path, digest, script, arm):
    """Verify a pinned training snapshot before deriving any replay graph."""
    verify(path, digest)
    saved = json.loads(path.read_bytes())
    if (saved["schema"], saved["script"], saved["arm"]) != (SCHEMA, script, arm):
        raise ValueError("Incompatible training graph")
    a, b = saved["earlier"], saved["later"]
    if a["split"] != "train" or b["split"] != "train" or set(a["groups"]) & set(b["groups"]):
        raise ValueError("Invalid graph lineage")
    return a, b


def _shuffle(counts):
    pairs = np.array(list(sorted(counts)), dtype=object)
    x, y = np.repeat(pairs, [counts[k] for k in sorted(counts)], axis=0).T
    return Counter(zip(x, np.random.default_rng(SEED).permutation(y)))


def _contexts(matrix):
    """Second-order directed Node2Vec walks with forward skip-gram contexts."""
    rng = np.random.default_rng(SEED)
    contexts = np.zeros_like(matrix)
    starts = np.repeat(np.arange(len(matrix)), WALKS)
    history = [starts]
    for _ in range(LENGTH):
        active = matrix.sum(1)[history[-1]] > 0
        if not active.any():
            break
        history = [column[active] for column in history]
        weights = matrix[history[-1]].copy()
        if len(history) > 1:
            previous = history[-2]
            weights *= np.where(matrix[previous] > 0, 1., 1 / OUTWARD_Q)
            rows = np.arange(len(previous))
            weights[rows, previous] = matrix[history[-1], previous] / RETURN_P
        cdf = np.cumsum(weights, axis=1, dtype=np.float64)
        nxt = (cdf <= rng.random((len(cdf), 1)) * cdf[:, -1:]).sum(1)
        for previous in history:
            np.add.at(contexts, (previous, nxt), 1)
        history = (history + [nxt])[-WINDOW:]
    return contexts


class _Predictor(nn.Module):
    def __init__(self, method, edges):
        super().__init__()
        self.method = method
        gen = torch.Generator().manual_seed(SEED)
        size = len(edges)

        def parameter(n, m):
            return nn.Parameter((torch.randn(n, m, generator=gen) / np.sqrt(n)).to(edges.device))

        self.embedding = parameter(WIDTH, size)
        self.decoder = parameter(WIDTH, size)
        if method == "rgcn":
            self.forward_edges = nn.functional.normalize(edges, p=1, dim=1)
            self.reverse_edges = nn.functional.normalize(edges.T, p=1, dim=1)
            self.outgoing, self.incoming, self.self_map = (parameter(WIDTH, WIDTH) for _ in range(3))
        elif method == "gat":
            self.transform, self.attention = parameter(WIDTH, WIDTH), parameter(WIDTH, 2)
            self.log_weights = (edges + torch.eye(size, device=edges.device)).log()
        elif method != "node2vec":
            raise ValueError("Unknown encoder")

    def forward(self):
        z = self.embedding.T
        if self.method == "rgcn":
            messages = self.forward_edges @ z @ self.outgoing + self.reverse_edges @ z @ self.incoming
            z = nn.functional.elu(messages + z @ self.self_map)
        elif self.method == "gat":
            z = z @ self.transform
            left, right = (z @ self.attention).T
            logits = nn.functional.leaky_relu(left[:, None] + right[None, :], .2)
            alpha = (logits + self.log_weights).softmax(dim=1)
            z = nn.functional.elu(alpha @ z)
        return z @ self.decoder


def _learn(matrix, method, device):
    edges = torch.as_tensor(matrix, device=device)
    targets = torch.as_tensor(_contexts(matrix), device=device) if method == "node2vec" else edges
    model = _Predictor(method, edges)
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE, foreach=False)
    weights = targets / targets.sum()
    for step in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        loss = -(weights * model().log_softmax(dim=1)).sum()
        if step == 0:
            initial = loss.detach()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = model()
        final = -(weights * logits.log_softmax(dim=1)).sum()
        if not torch.isfinite(final):
            raise ArithmeticError("Non-finite graph loss")
        return logits.cpu().numpy(), dict(initial_loss=initial.item(), loss=final.item(), targets=int(targets.sum().item()))


def _fit(counts, method, device):
    vocab = sorted({s for pair in counts for s in pair})
    index = {s: i for i, s in enumerate(vocab)}
    matrix = np.zeros((len(vocab), len(vocab)), dtype=np.float32)
    for (s, t), n in counts.items():
        matrix[index[s], index[t]] = n
    prior = matrix.sum(0)
    diagnostics = {}
    if method == "frequency":
        scores = np.broadcast_to(prior, matrix.shape)
    elif method == "neighbours":
        scores = matrix
    else:
        scores, diagnostics = _learn(matrix, method, device)

    def winners(row):
        return [vocab[i] for i in np.flatnonzero(row >= row.max() - 1e-7)]

    predictions = {s: winners(scores[i]) for i, s in enumerate(vocab) if matrix[i].any()}
    return dict(vocabulary=vocab, predictions=predictions, fallback=winners(prior), edges=len(counts),
                occurrences=sum(counts.values()), **diagnostics)


def _credit(fit, cases):
    by_group = {}
    known = set(fit["vocabulary"])
    fallback = unknown = 0
    for group, _, _, source, target in cases:
        choices = fit["predictions"].get(source, fit["fallback"])
        by_group.setdefault(group, []).append(int(target in choices) / len(choices))
        fallback += source not in fit["predictions"]
        unknown += target not in known
    return dict(per_parent=[fmean(values) for values in by_group.values()], fallback_queries=fallback,
                unseen_targets=unknown, top1=fmean(score for values in by_group.values() for score in values))


def _contrast(a, b):
    diff = np.subtract(a["per_parent"], b["per_parent"])
    interval = None
    if len(diff) > 1:
        draws = np.random.default_rng(SEED).choice(diff, size=(999, len(diff)))
        interval = np.quantile(draws.mean(1), [.025, .975]).tolist()
    return dict(delta=float(diff.mean()), interval95=interval, improved=int(sum(diff > 0)), declined=int(sum(diff < 0)))


def _panel(dataset, held, models, sizes, controls, contrasts_with, blocked):
    cases = _cases(held)
    groups = sorted({c[0] for c in cases})
    identity = fingerprint(map(repr, cases))
    scores, rows, contrasts = {}, [], {}
    reason = blocked or (None if cases else "No validation transitions")
    unavailable = {}
    for method, n in sizes.items():
        item = dict(dataset=dataset, method=method, metric="equal_parent_top1", n=len(groups), train_n=n,
                    eval_sha256=identity, status="COMPLETE")
        if method in controls:
            item["control"] = controls[method]
        if reason or method not in models:
            unavailable[method] = reason or "Shuffling left all edge counts unchanged"
            item.update(status="BLOCKED_DATA", reason=unavailable[method], value=None)
        else:
            scores[method] = _credit(models[method], cases)
            item["value"] = fmean(scores[method]["per_parent"])
        rows.append(item)
    for method, control in [*controls.items(), *contrasts_with]:
        if method in scores and control in scores:
            contrasts[f"{method}_minus_{control}"] = _contrast(scores[method], scores[control])
    return rows, dict(parents=groups, validation_parents=len(held), queries=len(cases), eval_sha256=identity,
                      scores=scores, contrasts=contrasts, reason=reason, blocked=unavailable)


def _compare(name, train, held, device):
    state = _state(train)
    graph = _counts(state)
    methods = ("frequency", "neighbours", *ENCODERS)
    sizes = {k: len(train) for k in (*methods, *("shuffled_" + m for m in methods[1:]))}
    models = {}
    reason = None
    if len(train) < 2 or len(graph) < 2:
        reason = "Need two training parents and at least two distinct directed edges"
    else:
        shuffled = _shuffle(graph)
        for method in methods:
            models[method] = _fit(graph, method, device)
            if method != "frequency" and shuffled != graph:
                models["shuffled_" + method] = _fit(shuffled, method, device)
    controls = {m: "neighbours" for m in ENCODERS}
    controls["neighbours"] = "frequency"
    comparisons = [(m, "shuffled_" + m) for m in methods[1:]]
    rows, panel = _panel(name + "-next", held, models, sizes, controls, comparisons, reason)
    novel = [case for case in _cases(held) if case[-2:] not in graph]
    panel["unseen_pairs"] = dict(queries=len(novel), scores={k: _credit(model, novel)["top1"]
                                  for k, model in models.items()} if novel else {})
    return rows, dict(train_parents=len(train), lineage=state["lineage"], models=models, panels=dict(next=panel))


def _divide(name, rows):
    batches = dict(earlier=[], later=[], excluded=[])
    for row in rows:
        if name == "linear-a":
            site = str(row.get("site") or "").strip().casefold()
            if site in ("", "unknown", "n/a", "none", "-", "uncertain") or "?" in site:
                batches["excluded"].append(row["group"])
                continue
            earlier = site == SITE
        else:
            earlier = int(fingerprint(["p114-v1", row["group"]])[:8], 16) % 2 == 0
        batches["earlier" if earlier else "later"].append(row)
    return batches


def _transfer(name, arm, train, held, device, stage):
    parts = _divide(name, train)
    path = stage / f"p114-{name}-memory.json"
    rule = "haghia triada then other known sites" if name == "linear-a" else "p114-v1 group hash parity"
    json_write(path, dict(schema=SCHEMA, script=name, arm=arm, rule=rule,
                          earlier=_state(parts["earlier"]), later=_state(parts["later"])))
    digest = sha(path)
    a, b = load_memory(path, digest, name, arm)
    old, new, replay = _counts(a), _counts(b), _counts(a, SUPPORT)
    sizes = {k: len(a["groups"]) + len(b["groups"]) for k in TRANSFER}
    sizes.update(frozen=len(a["groups"]), fresh=len(b["groups"]))
    models, reason = {}, None
    if min(sizes.values()) < 2 or min(len(old), len(new)) < 2 or not replay:
        reason = "Need two parents and two directed edges per tranche, plus independently repeated earlier evidence"
    else:
        graphs = dict(frozen=old, fresh=new, cumulative=new + replay, pooled=new + old)
        shuffled = _shuffle(replay)
        if shuffled != replay:
            graphs["shuffled"] = new + shuffled
        models = {k: _fit(v, "rgcn", device) for k, v in graphs.items()}
        models["pooled_neighbours"] = _fit(graphs["pooled"], "neighbours", device)
    held_parts = _divide(name, held)
    info = dict(rule=rule, excluded_train=parts["excluded"], excluded_validation=held_parts["excluded"],
                memory=path.name, sha256=digest, replay_edges=len(replay), replay_occurrences=sum(replay.values()),
                models=models, panels={})
    rows = []
    for side in ("earlier", "later"):
        comparisons = [("cumulative", m) for m in ("shuffled", "pooled", "pooled_neighbours")]
        controls = dict(cumulative="fresh", pooled="pooled_neighbours")
        if side == "earlier":
            controls.update(cumulative="frozen", fresh="frozen")
            comparisons.append(("cumulative", "fresh"))
        result, info["panels"][side] = _panel(name + "-" + side, held_parts[side], models, sizes, controls, comparisons, reason)
        rows.extend(result)
    return rows, info


def run(phase, data, arm, device, stage):
    if phase not in ("P112", "P114") or arm not in ARMS:
        raise ValueError("Expected a P112 or P114 arm")
    rows, scripts = [], {}
    for name in SCRIPTS:
        if name not in data:
            continue
        train, held = split(data, name, arm)
        if _validate(train, "train") & _validate(held, "validation"):
            raise ValueError("Training and validation parents overlap")
        if phase == "P112":
            result, scripts[name] = _compare(name, train, held, device)
        else:
            result, scripts[name] = _transfer(name, arm, train, held, device, stage)
        rows.extend(result)
    if not scripts:
        raise ValueError("No supported development panel")
    settings = dict(seed=SEED, width=WIDTH, steps=STEPS, learning_rate=RATE)
    if phase == "P112":
        settings.update(walks=WALKS, length=LENGTH, window=WINDOW, p=RETURN_P, q=OUTWARD_Q)
    else:
        settings.update(minimum_replay_parents=SUPPORT)
    json_write(stage / f"{phase.lower()}.json", dict(arm=arm, device=str(device), settings=settings,
               scripts=scripts, scope="development", reserved_test_evaluated=False))
    return rows
