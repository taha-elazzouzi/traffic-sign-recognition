"""Model A: a configurable CNN trained from scratch."""
from __future__ import annotations

import torch
from torch import nn


class TrafficSignCNN(nn.Module):
    """[(Conv-BN-ReLU) x n -> MaxPool] blocks, then Dropout-FC-ReLU-Dropout-FC.

    Returns logits; softmax is applied by the caller at inference time.
    """

    def __init__(self, num_classes: int, image_size: int = 64, channels=(32, 64, 128),
                 convs_per_block: int = 2, hidden_units: int = 256, dropout: float = 0.4):
        super().__init__()
        side = image_size // (2 ** len(channels))
        if side < 1:
            raise ValueError("Too many pooling blocks for this image size")
        layers: list[nn.Module] = []
        in_ch = 3
        for out_ch in channels:
            for _ in range(convs_per_block):
                layers += [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                           nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)]
                in_ch = out_ch
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(in_ch * side * side, hidden_units), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(hidden_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
