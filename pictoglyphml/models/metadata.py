import torch
from torch import nn
from torch.nn import functional as F


class MetadataEncoder(nn.Module):
    def __init__(self, category_sizes, text_vocab_size, embedding_dim=128, token_dim=32):
        super().__init__()
        self.categories = nn.ModuleList(nn.Embedding(size, token_dim) for size in category_sizes)
        self.text = nn.Embedding(text_vocab_size, token_dim, padding_idx=0)
        self.project = nn.Sequential(nn.Linear((len(category_sizes)+1)*token_dim+4, embedding_dim), nn.ReLU(), nn.Linear(embedding_dim, embedding_dim))

    def forward(self, categories, tokens, mask, dates, date_present):
        values = self.text(tokens)
        valid = mask.unsqueeze(-1).to(values.dtype)
        pooled = (values * valid).sum(1) / valid.sum(1).clamp_min(1)
        fields = [emb(categories[:, i]) for i, emb in enumerate(self.categories)]
        return F.normalize(self.project(torch.cat([*fields, pooled, dates, date_present], dim=1)), dim=1)


class ContextFusion(nn.Module):
    def __init__(self, visual_dim=128, metadata_dim=128, embedding_dim=128):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(visual_dim+metadata_dim, embedding_dim), nn.ReLU(), nn.Linear(embedding_dim, embedding_dim))

    def forward(self, visual, metadata):
        return F.normalize(self.project(torch.cat([visual, metadata], dim=-1)), dim=-1)
