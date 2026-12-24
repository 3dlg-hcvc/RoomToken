"""Embed the room, diffusion time and input tokens."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from mdirt.networks.unet import SliceUNet


class CondEmbedding(nn.Module):
    """Combine sinusoidal time features with the room embedding."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.dense0 = nn.Linear(width, width * 4)
        self.dense1 = nn.Linear(width * 4, width)

    def forward(self, t, room):
        half = self.width // 2
        frequencies = torch.arange(half, device=t.device, dtype=torch.float32)
        frequencies = torch.exp(frequencies * (-math.log(10000) / (half - 1)))
        angles = (t * 1000.0).float()[:, None] * frequencies[None, :]
        features = torch.cat((angles.sin(), angles.cos()), dim=1)
        return self.dense1(F.silu(self.dense0(features + room)))


class DiscreteClassifier(nn.Module):
    """Predict semantic logits and shared features for each room."""

    def __init__(self, cfg):
        super().__init__()
        width = cfg["feature_dim"]
        self.cond_embedding = CondEmbedding(width)
        self.input_embedding_4d = nn.Embedding(cfg["vocab_size"] + 1, width)
        self.self_cond_embedding_4d = nn.Embedding(cfg["vocab_size"] + 1, width)
        nn.init.zeros_(self.self_cond_embedding_4d.weight)
        self.self_cond_embedding_4d.requires_grad_(False)
        self.unet_wrapper = SliceUNet(cfg)

    def forward(self, tokens, t, room, spatial_room, attributes):
        condition = self.cond_embedding(t, room)
        embedded = self.input_embedding_4d(tokens) + attributes
        embedded = embedded + spatial_room[:, None, None, None, :]
        return self.unet_wrapper(embedded, condition)
