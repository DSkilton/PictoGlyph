"""Opt-in CPU comparison of bidirectional attention for single missing tokens."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .pg_image_library import sequence as p123
from .pg_unified import features, sources

WIDTH = 64
LAYOUTS = {"mha4": (4, 4), "mha8": (8, 8), "mha16": (16, 16), "gqa8_2": (8, 2), "mqa8_1": (8, 1)}
PAD, UNKNOWN, MASK = 0, 1, 2
LR = 0.006


class SelfAttention(nn.Module):
    def __init__(self, heads, kv_heads):
        super().__init__()
        if heads <= 0 or kv_heads <= 0 or WIDTH % heads or heads % kv_heads:
            raise ValueError("Query heads must divide the width and be divisible by key/value heads")
        self.heads, self.kv_heads = heads, kv_heads
        self.dim = WIDTH // heads
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, kv_heads * self.dim, bias=False)
        self.value = nn.Linear(WIDTH, kv_heads * self.dim, bias=False)
        self.output = nn.Linear(WIDTH, WIDTH, bias=False)

    def forward(self, states, visible):
        batch, length, width = states.shape

        def project(layer, count):
            return layer(states).view(batch, length, count, self.dim).transpose(1, 2)

        queries = project(self.query, self.heads)
        copies = self.heads // self.kv_heads
        keys = project(self.key, self.kv_heads).repeat_interleave(copies, dim=1)
        values = project(self.value, self.kv_heads).repeat_interleave(copies, dim=1)
        attended = F.scaled_dot_product_attention(queries, keys, values, attn_mask=visible[:, None, None, :])
        return self.output(attended.transpose(1, 2).reshape(batch, length, width))


class GapReader(nn.Module):
    def __init__(self, inventories, heads, kv_heads):
        super().__init__()
        self.embedding = nn.ModuleDict({name: nn.Embedding(len(tokens) + 3, WIDTH, padding_idx=PAD)
                                        for name, tokens in inventories.items()})
        self.positions = nn.Parameter(torch.randn(2 * p123.WIDTH + 1, WIDTH) * 0.1)
        self.pre_attention = nn.LayerNorm(WIDTH)
        self.feed_forward = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.readout = nn.ModuleDict({name: nn.Linear(WIDTH, len(tokens)) for name, tokens in inventories.items()})
        self.attention = SelfAttention(heads, kv_heads)

    def forward(self, corpus, windows):
        radius = p123.WIDTH
        ids = torch.where(windows >= 0, windows + 3, torch.where(windows == -1, UNKNOWN, PAD))
        centre = ids.new_full((len(ids), 1), MASK)
        ids = torch.cat((ids[:, :radius], centre, ids[:, radius:]), dim=1)
        states = self.embedding[corpus](ids) + self.positions
        states = states + self.attention(self.pre_attention(states), ids != PAD)
        gap = states[:, radius]
        return self.readout[corpus](self.norm(gap + self.feed_forward(gap)))


def fit(model, training, epochs, seed):
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    for _ in range(epochs):
        batches = []
        for name, (_, y) in training.items():
            indices = torch.as_tensor(rng.permutation(len(y)))
            batches.extend((name, batch) for batch in indices.split(p123.BATCH))
        rng.shuffle(batches)
        for name, indices in batches:
            x, y = training[name]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(name, x[indices]), y[indices])
            if not torch.isfinite(loss):
                raise ArithmeticError("Non-finite training loss")
            loss.backward()
            optimizer.step()
    return model.eval()


def score(corpus, method, scores, target, seed=None):
    y = target.numpy()
    return dict(corpus=corpus, method=method, seed=seed, n=len(y), unsupported=int((y < 0).sum()),
                top1=p123._score(scores, y, 1), top3=p123._score(scores, y, 3))


@torch.inference_mode()
def evaluate(model, method, panels, seed):
    for name, panel in panels.items():
        queries, target = panel["validation"]
        logits = torch.cat([model(name, x) for x in queries.split(p123.BATCH)])
        yield score(name, method, logits.numpy(), target, seed)


def experiment(records, arm="full", epochs=p123.EPOCHS, seeds=(p123.SEED,)):
    if epochs < 1 or not seeds or len(seeds) != len(set(seeds)) or any(s < 0 or s >= 2**63 for s in seeds):
        raise ValueError("Expected positive epochs and distinct non-negative seeds")
    if any(not isinstance(row.get("sequences"), list) or any(not isinstance(run, list) for run in row["sequences"])
           or not isinstance(row.get("group"), str) or not row["group"].strip() for row in records):
        raise ValueError("Expected named parent groups with lists of intact token runs")
    panels = p123._data(features.partition(records), arm)
    training = {key: panel["train"] for key, panel in panels.items()}
    inventories = {key: panel["tokens"] for key, panel in panels.items()}
    counts = {key: dict(parents=p["groups"], positions=len(p["train"][1]), vocabulary=len(p["tokens"]))
              for key, p in panels.items()}
    rows, models = [], {}
    for name, panel in panels.items():
        controls = p123._controls(panel)
        for method in ("frequency", "both_counts"):
            rows.append(score(name, method, controls[method], panel["validation"][1]))
    for seed in seeds:
        for method in ("bigru", *LAYOUTS):
            torch.manual_seed(seed)
            if method == "bigru":
                model = p123.SequenceModel(inventories, bidirectional=True)
                models[method] = dict(embedding=p123.EMBED, hidden_per_direction=p123.HIDDEN)
            else:
                heads, kv = LAYOUTS[method]
                model = GapReader(inventories, heads, kv)
                models[method] = dict(query_heads=heads, kv_heads=kv, head_width=WIDTH // heads)
            models[method]["parameters"] = sum(param.numel() for param in model.parameters())
            rows.extend(evaluate(fit(model, training, epochs, seed), method, panels, seed))
    settings = dict(arm=arm, epochs=epochs, seeds=list(seeds), attention_width=WIDTH, radius=p123.WIDTH,
                    batch=p123.BATCH, learning_rate=LR, torch=str(torch.__version__), numpy=np.__version__, device="cpu")
    return dict(settings=settings, training=counts, models=models, rows=rows, reserved_test_evaluated=False)


def fixture():
    rows = []
    for i in range(96):
        run = [str((i + j) % 7) for j in range(11)]
        if i == 95:
            run[5] = "unseen"
        rows.append(dict(corpus="linear-a", group=f"synthetic-{i}", split="train" if i < 80 else "validation", sequences=[run]))
    return rows


def read_input(args):
    if args.cache:
        rows, metadata = sources.from_cache(args.cache)
        if metadata.get("reserved_test_evaluated") is not False:
            raise ValueError("Expected a development cache")
        return rows, dict(kind="p123-cache", sha256=metadata["rows_sha256"])
    if args.records:
        data = args.records.read_bytes()
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        return rows, dict(kind="development-jsonl", sha256=hashlib.sha256(data).hexdigest())
    rows = fixture()
    return rows, dict(kind="synthetic", sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", action="store_true")
    source.add_argument("--records", type=Path, help="Pre-split P123-style train/validation JSONL")
    source.add_argument("--cache", type=Path, help="Existing local P123 research root")
    parser.add_argument("--arm", choices=("selected", "full"), default="full")
    parser.add_argument("--epochs", type=int, default=p123.EPOCHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[p123.SEED])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    torch.set_num_threads(2)
    records, source_info = read_input(args)
    result = experiment(records, args.arm, args.epochs, args.seeds)
    if source_info["kind"] == "synthetic":
        result["training"] = {"synthetic": result["training"]["linear-a"]}
        for row in result["rows"]:
            row["corpus"] = "synthetic"
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(dict(source=source_info, **result), stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
