"""Shared spatial image encoder and optional question-conditioned attention."""

import math

import torch
from torch import nn

from data import COLORS, VOCAB

MODES = ("image+question", "image-only", "question-only")
WIDTH = 48


class ShapeQuery(nn.Module):
    def __init__(self, mode="image+question"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        if mode != "question-only":
            self.vision = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((3, 3)),
                nn.Flatten(),
                nn.Linear(32 * 3 * 3, WIDTH),
                nn.ReLU(),
            )
        if mode != "image-only":
            self.words = nn.Embedding(len(VOCAB) + 1, WIDTH, padding_idx=0)
        if mode == "image+question":
            self.key = nn.Linear(WIDTH, WIDTH)
            self.query = nn.Linear(WIDTH, WIDTH)
        self.classifier = nn.Linear(WIDTH, len(COLORS))

    def forward(self, images, questions):
        if self.mode != "image-only":
            lengths = questions.ne(0).sum(1, keepdim=True).clamp_min(1)
            text = self.words(questions).sum(1) / lengths
        if self.mode == "question-only":
            return self.classifier(text)

        # Encode left and right slots with the same weights.
        images = images.float().div(255)
        left, right = images.chunk(2, dim=-1)
        patches = torch.stack((left, right), dim=1)
        slots = self.vision(patches.flatten(0, 1)).reshape(len(images), 2, WIDTH)
        if self.mode == "image-only":
            return self.classifier(slots.mean(1))

        match = (self.key(slots) * self.query(text).unsqueeze(1)).sum(-1)
        weights = torch.softmax(match / math.sqrt(WIDTH), dim=1)
        return self.classifier((slots * weights.unsqueeze(-1)).sum(1))
