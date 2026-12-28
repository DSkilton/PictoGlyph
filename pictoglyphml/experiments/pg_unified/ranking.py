"""Source-independent graph ranking and calibration from training parents only."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .features import Evidence, FEATURES, META_START, STREAMS, TASKS, build, fold, questions

SEED = 115
EPOCHS = 6
CHOICES = 12
BATCH = 2048
WIDTH = 16


class Ranker(nn.Module):
    """Score a candidate without seeing its code, corpus, answer or candidate position."""
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(len(FEATURES), WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1, bias=False))
        nn.init.zeros_(self.context[-1].weight)

    def forward(self, x):
        return baseline(x) + self.context(x).squeeze(-1)


def baseline(x):
    return x[..., 0] + x[..., 5] + x[..., 7]


def candidates(labels, width, rng):
    """Draw alternatives uniformly without replacement. A small vocabulary uses padding."""
    k = min(CHOICES, width)
    random = rng.random((len(labels), width), dtype=np.float32)
    random[np.arange(len(labels)), labels] = -1
    sampled = random.argpartition(k - 1, axis=1)[:, :k].copy()
    first, where = np.nonzero(sampled == labels[:, None])
    sampled[first, where] = sampled[:, 0]
    sampled[:, 0] = labels
    return sampled


@dataclass
class Batch:
    x: torch.Tensor
    sizes: torch.Tensor
    unsupported: int


def training(reference, held, rng):
    if not reference or not held or any(r["split"] != "train" for r in held):
        raise ValueError("Expected two nonempty training partitions")
    if {r["group"] for r in reference} & {r["group"] for r in held}:
        raise ValueError("A query cannot help construct its own training features")
    table = Evidence(build(reference))
    queries = list(questions(held))
    valid = [q for q in queries if q.target in table.vocab]
    x = np.zeros((len(valid), CHOICES, len(FEATURES)), dtype=np.float32)
    k = min(len(table.vocab), CHOICES)
    for start in range(0, len(valid), BATCH):
        part = valid[start:start + BATCH]
        sample = candidates(table.target(part), len(table.vocab), rng)
        x[start:start + len(part), :k] = table.features(part, sample)
    return Batch(torch.from_numpy(x), torch.full((len(x),), k, dtype=torch.long), len(queries) - len(valid))


def cross_fit(rows):
    """Fold zero is reserved for gate calibration. Its labels enter only the final refit."""
    rng = np.random.default_rng(SEED)
    buckets = [[row for row in rows if fold(row) == i] for i in range(5)]
    base = [row for bucket in buckets[1:] for row in bucket]
    chunks = [training([r for r in base if fold(r) != i], buckets[i], rng)
              for i in range(1, 5) if buckets[i]]
    if not chunks or not sum(len(b.x) for b in chunks):
        raise ValueError("No supported development queries")
    return chunks, base, buckets[0]


def fit(data, names, device):
    """Use the same scorer and optimiser throughout. Every stream has equal total loss weight."""
    torch.manual_seed(SEED)
    network = Ranker().to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.008, weight_decay=.002, foreach=False)
    sizes = {name: sum(len(block.x) for block in data[name]) for name in names}
    n = sum(sizes.values())
    if not n or not all(sizes.values()):
        raise ValueError("Each stream must contribute supported queries")
    batches = [block for name in names for block in data[name]]
    x = torch.cat([b.x for b in batches], 0).to(device)
    lengths = torch.cat([b.sizes for b in batches]).to(device)
    weights = torch.cat([torch.full((size,), n / (len(names) * size)) for size in sizes.values()]).to(device)
    positions = torch.arange(CHOICES, device=device)
    rng = torch.Generator().manual_seed(SEED)
    step = min(BATCH, max(64, n // 32))
    for _ in range(EPOCHS):
        order = torch.randperm(n, generator=rng).to(device)
        for indices in order.split(step):
            optimizer.zero_grad(set_to_none=True)
            scores = network(x.index_select(0, indices))
            logits = scores.masked_fill(positions >= lengths[indices, None], -torch.inf)
            loss = -(logits.log_softmax(1)[:, 0] * weights[indices]).sum() / step
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), max_norm=2.)
            optimizer.step()
    if not all(torch.isfinite(w).all().item() for w in network.parameters()):
        raise ArithmeticError("Non-finite model")
    return network.eval()


def fit_panel(data, device):
    shared = fit(data, list(data), device)
    specialists = {}
    for script in sorted({STREAMS[name][0] for name in data}):
        names = [name for name in data if STREAMS[name][0] == script]
        specialists[script] = fit(data, names, device)
    return shared, specialists


def credit(probabilities, labels, k=1):
    truth = probabilities[np.arange(len(labels)), labels.clip(min=0), None]
    above = (probabilities > truth).sum(axis=1)
    equal = (probabilities == truth).sum(axis=1)
    return np.where(labels >= 0, np.clip((k - above) / equal, 0., 1.), 0.)


def combine(shared, specialist, gate, mode):
    if mode == "hard":
        mode = gate["route"]
    if mode == "specialist":
        return specialist
    if mode == "shared":
        return shared
    if mode != "soft":
        raise ValueError("Expected shared, specialist, soft or hard routing")
    w = gate["weight"]
    return (1. - w) * shared + w * specialist


@torch.inference_mode()
def score(table, queries, shared, specialist, transfer=None, diagnostics=True):
    device = next(shared.parameters()).device
    result = {}
    for start in range(0, len(queries), 512):
        x = torch.from_numpy(table.features(queries[start:start + 512])).to(device)
        logits = dict(shared=shared(x), specialist=specialist(x))
        if diagnostics:
            logits.update(frequency=x[..., 0], counts=baseline(x))
            if transfer is not None:
                logits["transfer"] = transfer(x)
            x[..., META_START:] = 0
            logits["no_metadata"] = shared(x)
        for name, values in logits.items():
            result.setdefault(name, []).append(values.softmax(1).cpu().numpy())
    return {k: np.concatenate(parts) for k, parts in result.items()}


def gate(queries, y, shared, specialist):
    """Prefer a shared fallback when there are very few independent calibration groups."""
    take = np.flatnonzero(y >= 0)
    parents = len({queries[i].group for i in take})
    result = dict(weight=0., route="shared", calibration_n=len(take), calibration_parents=parents,
                  calibration_queries=len(y), reason="insufficient supported calibration data")
    if parents < 3 or len(take) < 20:
        return result
    correct = {key: float(credit(a, y).mean()) for key, a in (("shared", shared), ("specialist", specialist))}
    p, q = shared[take, y[take]].astype(float), specialist[take, y[take]].astype(float)
    losses = []
    for i in range(11):
        w = i / 10
        nll = -np.log(np.maximum((1 - w) * p + w * q, 1e-12)).sum()
        losses.append(float(nll + 2 * (w - .5) ** 2))
    best = min(range(11), key=lambda i: (losses[i], abs(5 - i), i))
    result.update(weight=best / 10, route="specialist" if correct["specialist"] > correct["shared"] else "shared",
                  reason="training-only calibration", top1=correct, penalised_nll=losses)
    return result


def calibrate(base, held, shared, specialist):
    table = Evidence(build(base))
    queries = list(questions(held))
    gates = {}
    for task in TASKS:
        subset = [q for q in queries if q.task == task]
        scores = score(table, subset, shared, specialist, diagnostics=False)
        blank = np.empty((0, len(table.vocab)))
        gates[task] = gate(subset, table.target(subset), scores.get("shared", blank), scores.get("specialist", blank))
    return gates
