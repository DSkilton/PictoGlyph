"""Compare past-only and two-sided recovery on identical intact positions."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..pg_extended_research.common import csv_write, json_write
from ..pg_unified import features, sources

SEED = 17
WIDTH = 4
EMBED = 24
HIDDEN = 32
EPOCHS = 8
BATCH = 1024
METHODS = ("frequency", "left_counts", "gru", "both_counts", "bigru")


def identity(root):
    return sources.from_cache(root)[1]["rows_sha256"]


def _selected(rows):
    def keep(row):
        key = f"pg-sequence-{SEED}:" + features.group_key(row)
        return sha256(key.encode()).digest()[0] < 64
    return [row for row in rows if keep(row)]


def _examples(rows, vocab):
    windows, targets = [], []
    for row in rows:
        for run in row["sequences"]:
            ids = [vocab.get(t, -1) for t in run]
            padded = [-2] * WIDTH + ids + [-2] * WIDTH
            for i in range(1, len(ids)-1):
                windows.append(padded[i:i+WIDTH] + padded[i+WIDTH+1:i+2*WIDTH+1])
                targets.append(ids[i])
    if not windows:
        raise ValueError("No intact positions with neighbours on both sides")
    return torch.tensor(windows), torch.tensor(targets)


def _data(parts, arm):
    if arm not in ("selected", "full"):
        raise ValueError("Unknown sequence arm")
    datasets = {}
    for name, groups in parts.items():
        rows = groups["train"] if arm == "full" else _selected(groups["train"])
        tokens = sorted({t for r in rows for run in r["sequences"] for t in run})
        if len(tokens) < 2:
            raise ValueError(f"Insufficient training inventory in {name}")
        vocab = {t: i for i, t in enumerate(tokens)}
        datasets[name] = dict(tokens=tokens, groups=len(rows), train=_examples(rows, vocab),
                              validation=_examples(groups["validation"], vocab))
    return datasets


class SequenceModel(nn.Module):
    def __init__(self, vocabularies, bidirectional):
        super().__init__()
        self.both = bidirectional
        self.offsets = {}
        size = 2
        for key, values in vocabularies.items():
            self.offsets[key] = size
            size += len(values)
        self.embedding = nn.Embedding(size, EMBED, padding_idx=0)
        self.encoder = nn.GRU(EMBED, HIDDEN, batch_first=True, bidirectional=bidirectional)
        self.heads = nn.ModuleDict({k: nn.Linear(HIDDEN * (1 + int(bidirectional)), len(v)) for k, v in vocabularies.items()})

    def forward(self, key, x):
        if not self.both:
            x = x[:, :WIDTH]
        ids = torch.where(x >= 0, x + self.offsets[key], x + 2)
        output, _ = self.encoder(self.embedding(ids))
        state = output[:, WIDTH-1, :HIDDEN]
        if self.both:
            state = torch.cat((state, output[:, WIDTH, HIDDEN:]), dim=1)
        return self.heads[key](state)


def _fit(data, both, device, epochs):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = SequenceModel({k: panel["tokens"] for k, panel in data.items()}, both).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=.006)
    inputs = {k: tuple(t.to(device) for t in d["train"]) for k, d in data.items()}
    for epoch in range(epochs):
        batches = []
        for key, (_, y) in inputs.items():
            ix = torch.as_tensor(rng.permutation(len(y)), device=device)
            batches.extend((key, indices) for indices in ix.split(BATCH))
        rng.shuffle(batches)
        for key, ix in batches:
            x, y = inputs[key]
            optimiser.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(key, x[ix]), y[ix])
            loss.backward()
            optimiser.step()
        print(f"{'BiGRU' if both else 'GRU'} · epoch {epoch+1}/{epochs}", flush=True)
    return net.eval()


def _contexts(row, both):
    for k in range(1, WIDTH + 1):
        left = tuple(row[WIDTH-k:WIDTH])
        yield ("left", left)
        if both:
            right = tuple(row[WIDTH:WIDTH+k])
            yield ("right", right)
            yield ("frame", left, right)


def _controls(panel):
    x, y = panel["train"]
    query = panel["validation"][0].tolist()
    requested = {c for row in query for c in _contexts(row, True)}
    tables = defaultdict(Counter)
    for row, token in zip(x.tolist(), y.tolist()):
        for context in _contexts(row, True):
            if context in requested:
                tables[context][token] += 1
    prior = np.bincount(y.numpy(), minlength=len(panel["tokens"])) / len(y)
    left = np.tile(prior, (len(query), 1))
    both = left.copy()
    for i, row in enumerate(query):
        for context in _contexts(row, True):
            if context not in tables:
                continue
            counts = tables[context]
            mass = sum(counts.values()) + 4
            ix = list(counts)
            values = np.array(list(counts.values()))
            for scores in ((left, both) if context[0] == "left" else (both,)):
                scores[i] *= 4
                scores[i, ix] += values
                scores[i] /= mass
    return dict(frequency=np.broadcast_to(prior, left.shape), left_counts=left, both_counts=both)


def _score(values, answers, k):
    if not np.isfinite(values).all():
        raise ValueError("Non-finite scores")
    truth = values[np.arange(len(answers)), answers.clip(min=0), None]
    ahead = (values > truth).sum(1)
    tied = (values == truth).sum(1)
    return float((np.clip((k-ahead)/tied, 0, 1) * (answers >= 0)).mean())


@torch.inference_mode()
def _report(arm, data, models, device):
    rows = []
    for key, panel in data.items():
        query, target = panel["validation"]
        scores = _controls(panel)
        for name, net in models.items():
            scores[name] = torch.cat([net(key, x.to(device)).cpu() for x in query.split(BATCH)]).numpy()
        y = target.numpy()
        for method in METHODS:
            rows.append(dict(arm=arm, corpus=key, n=len(y), unsupported=int((y < 0).sum()), method=method,
                             top1=_score(scores[method], y, 1), top3=_score(scores[method], y, 3)))
    for method in METHODS:
        by_corpus = [r for r in rows if r["method"] == method]
        n = sum(r["n"] for r in by_corpus)
        metrics = {k: sum(r[k]*r["n"] for r in by_corpus)/n for k in ("top1", "top3")}
        rows.append(dict(arm=arm, corpus="all", n=n, unsupported=sum(r["unsupported"] for r in by_corpus),
                         method=method, **metrics))
    return rows


def experiment(records, device, epochs=EPOCHS):
    parts = features.partition(records)
    rows, weights, training = [], {}, {}
    for arm in ("selected", "full"):
        data = _data(parts, arm)
        training[arm] = {k: dict(groups=r["groups"], positions=len(r["train"][1]), vocabulary=len(r["tokens"]))
                         for k, r in data.items()}
        print(f"Sequence models · {arm} · {sum(r['positions'] for r in training[arm].values()):,} positions", flush=True)
        models = {name: _fit(data, name == "bigru", device, epochs) for name in ("gru", "bigru")}
        rows.extend(_report(arm, data, models, device))
        weights[arm] = dict(vocabularies={k: r["tokens"] for k, r in data.items()},
                            **{name: {k: t.cpu() for k, t in net.state_dict().items()} for name, net in models.items()})
    return rows, weights, training


def run(root, stage, device, expected=None):
    stage = Path(stage)
    if not stage.is_dir() or any(stage.iterdir()):
        raise ValueError("Expected an empty sequence output directory")
    if torch.device(device).type == "cpu":
        torch.set_num_threads(2)
    records, source = sources.from_cache(root)
    if expected is not None and source["rows_sha256"] != expected:
        raise ValueError("Sequence study source identity changed")
    rows, weights, training = experiment(records, device)
    settings = dict(seed=SEED, epochs=EPOCHS, width=WIDTH, embedding=EMBED, hidden=HIDDEN, batch=BATCH)
    torch.save(dict(format="pg-sequence-1", settings=settings, arms=weights), stage / "model.pt")
    csv_write(stage / "summary.csv", rows, list(rows[0]))
    summary = dict(rows=rows, training=training, sources=source, settings=settings,
                   device=str(device), reserved_test_evaluated=False)
    json_write(stage / "summary.json", summary)
    return summary


def predict(checkpoint, corpus, left, right=(), arm="full"):
    """Rank in-corpus tokens around a gap, or after a left context if no right neighbour is supplied."""
    if not left or len(left) > WIDTH or len(right) > WIDTH or isinstance(left, str) or isinstance(right, str):
        raise ValueError("Supply one to four preceding tokens and up to four following tokens as lists")
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if bundle["format"] != "pg-sequence-1" or arm not in bundle["arms"]:
        raise ValueError("Unsupported sequence checkpoint or arm")
    weights = bundle["arms"][arm]
    tokens = weights["vocabularies"].get(corpus)
    if not tokens:
        raise ValueError("Unknown corpus")
    method = "bigru" if right else "gru"
    net = SequenceModel(weights["vocabularies"], bool(right))
    net.load_state_dict(weights[method], strict=True)
    net.eval()
    vocab = {token: i for i, token in enumerate(tokens)}
    context = list(left) + list(right)
    ids = [-2] * (WIDTH-len(left)) + [vocab.get(t, -1) for t in context] + [-2] * (WIDTH-len(right))
    with torch.inference_mode():
        p = net(corpus, torch.tensor([ids])).softmax(-1)[0].numpy()
    ranking = np.argsort(-p, kind="stable")[:5]
    return dict(corpus=corpus, method=method, arm=arm, unknown=[t for t in context if t not in vocab],
                candidates=[dict(token=tokens[i], probability=float(p[i])) for i in ranking])
