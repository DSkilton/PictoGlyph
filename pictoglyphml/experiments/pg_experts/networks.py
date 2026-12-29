"""Shared, bidirectional gap readers with per-stream inventories and output layers."""

import torch
from torch import nn
from torch.nn import functional as F

from ..pg_image_library.sequence import WIDTH as RADIUS

PAD, UNKNOWN, MASK = 0, 1, 2


class Rotary(nn.Module):
    def __init__(self, dim):
        super().__init__()
        frequencies = 10000.0 ** (-torch.arange(0, dim, 2).float() / dim)
        phase = torch.outer(torch.arange(-RADIUS, RADIUS + 1).float(), frequencies)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)

    def forward(self, x):
        even, odd = x[..., ::2], x[..., 1::2]
        cos, sin = self.cos.to(x.dtype), self.sin.to(x.dtype)
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class GapAttention(nn.Module):
    """One query at relative position zero. Only its neighbours require explicit rotation."""

    def __init__(self, width, heads, kv_heads, rope, latent):
        super().__init__()
        self.heads, self.kv_heads = heads, kv_heads
        self.dim = width // heads
        self.query = nn.Linear(width, width, bias=False)
        rank = width // 4 if latent else width
        self.compress = nn.Linear(width, rank, bias=False) if latent else nn.Identity()
        self.key = nn.Linear(rank, kv_heads * self.dim, bias=False)
        self.value = nn.Linear(rank, kv_heads * self.dim, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.rotate = Rotary(self.dim) if rope else nn.Identity()

    def forward(self, states, visible):
        batch, length, width = states.shape
        q = self.query(states[:, RADIUS]).reshape(batch, self.heads, 1, self.dim)
        z = self.compress(states)
        k = self.key(z).view(batch, length, self.kv_heads, self.dim).transpose(1, 2)
        v = self.value(z).view(batch, length, self.kv_heads, self.dim).transpose(1, 2)
        k = self.rotate(k)
        if self.heads != self.kv_heads:
            copies = self.heads // self.kv_heads
            k = k.repeat_interleave(copies, dim=1)
            v = v.repeat_interleave(copies, dim=1)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=visible[:, None, None, :])
        return self.output(context.reshape(batch, width))


class RoutedFFN(nn.Module):
    """One always-on expert plus four per-gap experts with a shared router."""

    def __init__(self, width, mode):
        super().__init__()
        self.mode = mode
        self.router = nn.Linear(width, 4, bias=False)

        def expert():
            return nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))

        self.shared = expert()
        self.experts = nn.ModuleList(expert() for _ in range(4))

    def routing(self, states):
        probs = self.router(states).float().softmax(-1)
        if self.mode == "soft":
            return probs, probs
        k = 1 if self.mode == "hard" else 2
        scores, ids = probs.topk(k, dim=-1)
        if k == 1:
            weights = 1 + (scores - scores.detach())
        else:
            weights = scores / scores.sum(-1, keepdim=True)
        return probs, torch.zeros_like(probs).scatter(1, ids, weights)

    def forward(self, states):
        probs, weights = self.routing(states)
        usage = weights.detach().mean(0)
        penalty = 0.01 * len(self.experts) * (usage * probs.mean(0)).sum()
        result = self.shared(states)
        weights = weights.to(result.dtype)
        for i, expert in enumerate(self.experts):
            if self.mode == "soft":
                result = result + weights[:, i, None] * expert(states)
            else:
                ids = torch.where(weights[:, i] != 0)[0]
                contribution = weights[ids, i, None] * expert(states.index_select(0, ids))
                result = result.index_add(0, ids, contribution)
        return result, penalty


class GapReader(nn.Module):
    def __init__(self, inventories, width=64, heads=8, kv_heads=None, rope=False, rms=False, latent=False, moe="none"):
        super().__init__()
        kv_heads = heads if kv_heads is None else kv_heads
        if any(type(x) is not int or x <= 0 for x in (width, heads, kv_heads)) or width % heads or heads % kv_heads:
            raise ValueError("Query heads must divide width and be divisible by key/value heads")
        if (rope and (width // heads) % 2) or (latent and width % 4):
            raise ValueError("Rotary heads need even dimensions and latent width must be divisible by four")
        if moe not in ("none", "soft", "hard", "top2") or any(type(x) is not bool for x in (rope, rms, latent)):
            raise ValueError("Invalid attention or expert configuration")
        if not inventories or any(len(tokens) < 2 or len(tokens) != len(set(tokens)) for tokens in inventories.values()):
            raise ValueError("Expected at least two distinct tokens per inventory")
        norm = nn.RMSNorm if rms else nn.LayerNorm
        self.embedding = nn.ModuleDict({name: nn.Embedding(len(tokens) + 3, width, padding_idx=PAD)
                                        for name, tokens in inventories.items()})
        self.positions = None if rope else nn.Parameter(torch.randn(2 * RADIUS + 1, width) * 0.1)
        self.pre_attention = norm(width, eps=1e-5)
        if moe == "none":
            self.feed_forward = nn.Sequential(norm(width, eps=1e-5), nn.Linear(width, 2 * width), nn.GELU(),
                                              nn.Linear(2 * width, width))
        else:
            self.feed_forward = nn.Sequential(norm(width, eps=1e-5), RoutedFFN(width, moe))
        self.norm = norm(width, eps=1e-5)
        self.readout = nn.ModuleDict({name: nn.Linear(width, len(tokens)) for name, tokens in inventories.items()})
        self.attention = GapAttention(width, heads, kv_heads, rope, latent)
        self.aux_loss = 0.0

    def forward(self, corpus, windows):
        if windows.ndim != 2 or windows.size(1) != 2 * RADIUS or not len(windows):
            raise ValueError("Expected a batch of P123 neighbour windows with centre removed")
        ids = torch.where(windows >= 0, windows + 3, torch.where(windows == -1, UNKNOWN, PAD))
        centre = ids.new_full((len(ids), 1), MASK)
        ids = torch.cat((ids[:, :RADIUS], centre, ids[:, RADIUS:]), dim=1)
        states = self.embedding[corpus](ids)
        if self.positions is not None:
            states = states + self.positions
        gap = states[:, RADIUS] + self.attention(self.pre_attention(states), ids != PAD)
        update = self.feed_forward(gap)
        if isinstance(update, tuple):
            update, self.aux_loss = update
        return self.readout[corpus](self.norm(gap + update))


def build(inventories, config):
    return GapReader(inventories, **config)
