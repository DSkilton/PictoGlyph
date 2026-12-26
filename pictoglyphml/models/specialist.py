from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from pictoglyphml.configuration import learning as C


@dataclass(frozen=True)
class ModelConfig:
    classes: int
    architecture: str = C.ARCHITECTURES[-1]
    size: int = C.DEFAULT_SPECIALIST_INTS['size']
    width: int = C.DEFAULT_SPECIALIST_INTS['width']
    depth: int = C.DEFAULT_SPECIALIST_INTS['depth']
    heads: int = C.DEFAULT_SPECIALIST_INTS['heads']
    embedding: int = C.DEFAULT_SPECIALIST_INTS['embedding']
    expansion: int = C.DEFAULT_SPECIALIST_INTS['expansion']
    dropout: float = C.DEFAULT_SPECIALIST_FLOATS['dropout']

    def __post_init__(self):
        if self.architecture not in C.ARCHITECTURES or min(self.classes, self.size, self.width, self.depth, self.heads, self.embedding, self.expansion) < 1:
            raise ValueError('Invalid model configuration')
        if self.size % 16 or self.width % self.heads or not 0 <= self.dropout < 1:
            raise ValueError('Incompatible attention or image dimensions')


class SpecialistModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.width
        if config.architecture == 'vit':
            self.stem = nn.Conv2d(3, d, 16, stride=16)
        else:
            layers, channels = [], 3
            for width in (32, 64, 128, d):
                layers.extend([nn.Conv2d(channels, width, 3, stride=2, padding=1, bias=False), nn.GroupNorm(1, width), nn.GELU()])
                channels = width
            self.stem = nn.Sequential(*layers)
        if config.architecture != 'cnn':
            self.position = nn.Parameter(torch.zeros(1, (config.size // 16) ** 2, d))
            nn.init.trunc_normal_(self.position, std=.02)
            self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, config.heads, d * config.expansion, config.dropout, activation='gelu', batch_first=True, norm_first=True), config.depth, enable_nested_tensor=False)
            for block in self.encoder.layers:
                for parameter in block.parameters():
                    if parameter.ndim > 1:
                        nn.init.xavier_uniform_(parameter)
        self.norm = nn.LayerNorm(d)
        self.identity = nn.Linear(d, config.embedding)
        self.structure = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, config.embedding))
        self.classifier = nn.Linear(config.embedding, config.classes)

    def forward(self, images):
        tokens = self.stem(images).flatten(2).transpose(1, 2)
        if self.config.architecture != 'cnn':
            tokens = self.encoder(tokens + self.position)
        pooled = self.norm(tokens.mean(dim=1))
        identity = self.identity(pooled)
        return self.classifier(identity), F.normalize(identity, dim=-1), F.normalize(self.structure(pooled), dim=-1)


def contrastive(embedding, labels, temperature=.1):
    z = F.normalize(embedding.float(), dim=-1)
    logits = z @ z.T / temperature
    diagonal = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    positive = labels[:, None].eq(labels[None, :]) & ~diagonal
    count = positive.sum(1)
    valid = count > 0
    if not valid.any():
        return z.sum() * 0
    denominator = torch.logsumexp(logits.masked_fill(diagonal, -torch.inf), dim=1)
    logp = logits - denominator[:, None]
    return -(logp.masked_fill(~positive, 0).sum(1)[valid] / count[valid]).mean()


def occlude(images, fraction, generator=None):
    if not 0 <= fraction <= 1:
        raise ValueError('Invalid occlusion fraction')
    if fraction == 0:
        return images.clone()
    result = images.clone()
    height, width = images.shape[-2:]
    side = max(1, round(fraction ** .5 * min(height, width)))
    for i in range(len(images)):
        y = int(torch.randint(height - side + 1, (), generator=generator))
        x = int(torch.randint(width - side + 1, (), generator=generator))
        result[i, :, y:y+side, x:x+side] = 1
    return result
