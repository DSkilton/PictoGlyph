import torch
from torch import nn
from torch.nn import functional as F


class GlyphCNN(nn.Module):
    def __init__(self, classes, embedding_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(128 * 4 * 4, embedding_dim)
        )
        self.classifier = nn.Linear(embedding_dim, classes)

    def forward(self, images):
        embedding = F.normalize(self.encoder(images), dim=1)
        return self.classifier(embedding), embedding
