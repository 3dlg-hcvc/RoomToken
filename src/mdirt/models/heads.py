"""Predict per-object geometry and per-slice attributes."""

import torch
from torch import Tensor, nn


class InstanceHead(nn.Module):
    """Regress geometry from pooled instance features."""

    def __init__(self, feature_dim, outputs, hidden_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, outputs),
        )
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)

    def forward(self, pooled_features: Tensor) -> Tensor:
        return self.mlp(pooled_features)


class _SpatialResidualBlock2d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8 if channels % 8 == 0 else 1, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8 if channels % 8 == 0 else 1, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


class SpatialResidualFactorizedAttributeHead(nn.Module):
    """Predict color and facing with spatial refinement of backbone features."""

    def __init__(
        self,
        feature_dim: int,
        num_slices: int,
        num_semantic: int,
        num_colors: int = 9,
        num_parts: int = 3,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.num_slices = int(num_slices)
        self.hidden_dim = int(hidden_dim)
        self.slice_proj = nn.Linear(feature_dim, self.num_slices * self.hidden_dim)
        self.slice_pos = nn.Parameter(torch.zeros(self.num_slices, self.hidden_dim))
        self.spatial_blocks = nn.ModuleList(
            [
                _SpatialResidualBlock2d(self.hidden_dim),
                _SpatialResidualBlock2d(self.hidden_dim),
            ]
        )
        self.slice_mix = nn.Sequential(
            nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1, groups=self.hidden_dim),
            nn.SiLU(),
            nn.Conv1d(self.hidden_dim, self.hidden_dim, kernel_size=1),
        )
        self.sem_gate = nn.Sequential(
            nn.LayerNorm(num_semantic),
            nn.Linear(num_semantic, 2 * self.hidden_dim),
        )
        self.color_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, num_colors),
        )
        self.part_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, num_parts),
        )

        nn.init.normal_(self.slice_proj.weight, std=0.02)
        nn.init.zeros_(self.slice_proj.bias)
        nn.init.zeros_(self.slice_mix[-1].weight)
        nn.init.zeros_(self.slice_mix[-1].bias)
        for module in (self.sem_gate[-1], self.color_head[-1], self.part_head[-1]):
            nn.init.normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)

    def forward(self, backbone_features: Tensor, semantic_logits: Tensor | None = None) -> dict:
        B, H, W, _ = backbone_features.shape
        h = self.slice_proj(backbone_features)
        h = h.view(B, H, W, self.num_slices, self.hidden_dim)
        h = h + self.slice_pos.view(1, 1, 1, self.num_slices, self.hidden_dim)

        x = h.permute(0, 3, 4, 1, 2).reshape(B * self.num_slices, self.hidden_dim, H, W)
        for block in self.spatial_blocks:
            x = block(x)
        h = x.reshape(B, self.num_slices, self.hidden_dim, H, W).permute(0, 3, 4, 1, 2)

        mixed = h.permute(0, 1, 2, 4, 3).reshape(B * H * W, self.hidden_dim, self.num_slices)
        mixed = self.slice_mix(mixed).reshape(B, H, W, self.hidden_dim, self.num_slices)
        h = h + mixed.permute(0, 1, 2, 4, 3)

        if semantic_logits is not None:
            sem = semantic_logits.to(dtype=torch.float32)
            gate, bias = self.sem_gate(sem).to(dtype=h.dtype).chunk(2, dim=-1)
            h = h * torch.sigmoid(gate) + bias

        return {
            "color": self.color_head(h),
            "part": self.part_head(h),
        }
