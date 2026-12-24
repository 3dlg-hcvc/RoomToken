"""Masked diffusion conditioned on room type and fixed architecture."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from tqdm.auto import tqdm

from mdirt.models.backward import DiscreteClassifier
from mdirt.models.heads import InstanceHead, SpatialResidualFactorizedAttributeHead
from mdirt.utils.arch_fields import DEFAULT_ARCH_FIELD_CHANNELS, build_arch_fields
from mdirt.utils.factorized_tokens import (
    PART_NONE,
    project_factorized_channels,
    project_factorized_sampling_state,
)

from .geometry import geometry_loss, predict_geometry


def keep_probability(t):
    """Probability of observing a semantic token at time t."""
    eps = 1e-4
    return (1.0 - 2 * eps) * (1.0 - t) + eps


def masked_cross_entropy(logits, target, mask):
    """Sum the masked losses per room and average over the batch."""
    losses = F.cross_entropy(logits.flatten(0, -2), target.flatten(), reduction="none")
    losses = losses.reshape_as(target) * mask
    return losses.flatten(1).sum(dim=1).mean()


def sample_channel(logits, tokens, mask_id, probability, generator):
    """Draw a token or retain the mask at each hidden position."""
    probability = probability[:, None, None, None].expand_as(tokens)
    values = probability[..., None] * logits.softmax(dim=-1)
    distribution = torch.cat([values, (1 - probability)[..., None]], dim=-1)
    draws = torch.multinomial(distribution.flatten(0, -2), 1, generator=generator)
    return torch.where(tokens == mask_id, draws.view_as(tokens), tokens)


def attribute_logits(logits, semantic, semantic_mask, none_id, fixed):
    """Restrict instance colors and facing to furniture cells."""
    known = semantic != semantic_mask
    background = (known & (semantic < 5)) | fixed
    furniture = known & (semantic >= 5)
    logits = logits.clone()
    logits[..., :none_id].masked_fill_(background[..., None], -1e9)
    logits[..., none_id].masked_fill_(furniture, -1e9)
    return logits


class MDiRT(nn.Module):
    """Denoise semantics, instance colors and facing directions."""

    def __init__(self, cfg):
        super().__init__()
        self.data_shape = tuple(cfg["data_shape"])
        self.vocab_size = cfg["vocab_size"]
        self.timesteps = cfg["timesteps"]
        self.factor_num_colors = cfg["factor_num_colors"]
        self.factor_color_none_id = self.factor_num_colors
        self.factor_color_vocab_size = self.factor_num_colors + 1
        self.factor_part_vocab_size = PART_NONE + 1
        self.mask_ids = (self.vocab_size, self.factor_color_vocab_size, self.factor_part_vocab_size)
        self.corruption = cfg["token_corrupt_prob"]
        self.color_weight = cfg["color_loss_weight"]
        self.part_weight = cfg["part_loss_weight"]
        self.geometry_weights = (cfg["lambda_orient"], cfg["lambda_height"], cfg["lambda_offset"])
        self.radii = {
            "clearance_radius_px": cfg["arch_field_clearance_radius_px"],
            "door_access_radius_px": cfg["arch_field_door_access_radius_px"],
            "window_view_radius_px": cfg["arch_field_window_view_radius_px"],
        }

        width = cfg["feature_dim"]
        self.cond_embeddings = nn.Embedding(cfg["classes"], width)
        self.spatial_room_emb = nn.Embedding(cfg["classes"], width)
        nn.init.zeros_(self.spatial_room_emb.weight)
        self.classifier = DiscreteClassifier(cfg)
        self.color_embedding_4d = nn.Embedding(self.factor_color_vocab_size + 1, width)
        self.part_embedding_4d = nn.Embedding(self.factor_part_vocab_size + 1, width)
        self.arch_field_projection = nn.Sequential(
            nn.Linear(len(DEFAULT_ARCH_FIELD_CHANNELS), width), nn.SiLU(), nn.Linear(width, width)
        )
        nn.init.normal_(self.arch_field_projection[0].weight, std=0.02)
        nn.init.zeros_(self.arch_field_projection[0].bias)
        nn.init.zeros_(self.arch_field_projection[-1].weight)
        nn.init.zeros_(self.arch_field_projection[-1].bias)
        self.factorized_attr_head = SpatialResidualFactorizedAttributeHead(
            feature_dim=width,
            num_slices=self.data_shape[-1],
            num_semantic=self.vocab_size,
            num_colors=self.factor_color_vocab_size,
            num_parts=self.factor_part_vocab_size,
            hidden_dim=cfg["factor_attr_dim"],
        )
        nn.init.normal_(self.color_embedding_4d.weight, std=0.02)
        nn.init.normal_(self.part_embedding_4d.weight, std=0.02)
        self.orient_head = InstanceHead(width, 2)
        self.height_head = InstanceHead(width, 1)
        self.offset_head = InstanceHead(width, 1)

    def _backbone(self, tokens, t, labels, fields):
        semantic, color, part = tokens
        extra = self.color_embedding_4d(color) + self.part_embedding_4d(part)
        extra = extra + self.arch_field_projection(fields).to(extra.dtype)
        return self.classifier(
            semantic, t, self.cond_embeddings(labels), self.spatial_room_emb(labels), extra
        )

    def _attributes(self, features, semantic, logits):
        """Use observed classes where available and predicted logits elsewhere."""
        known = semantic != self.vocab_size
        one_hot = F.one_hot(semantic.clamp_max(self.vocab_size - 1), self.vocab_size)
        gate = torch.where(known[..., None], one_hot.to(logits.dtype) * 8.0, logits)
        return self.factorized_attr_head(features, gate)

    def _project(self, tokens, fixed):
        return project_factorized_sampling_state(
            *tokens, *self.mask_ids, boundary_mask=fixed, num_colors=self.factor_num_colors
        )

    def _noise(self, tokens, fixed, alpha):
        """Mask semantic tokens and hide their attributes together."""
        semantic, color, part = tokens
        visible = torch.rand_like(semantic, dtype=torch.float32) < alpha
        attributes = visible & (torch.rand_like(semantic, dtype=torch.float32) < alpha)
        semantic_mask = ~(visible | fixed)
        attribute_mask = ~(attributes | fixed)
        noisy = (
            semantic.masked_fill(semantic_mask, self.vocab_size),
            color.masked_fill(attribute_mask, self.factor_color_vocab_size).masked_fill(
                fixed, self.factor_color_none_id
            ),
            part.masked_fill(attribute_mask, self.factor_part_vocab_size).masked_fill(fixed, PART_NONE),
        )
        if self.training and self.corruption > 0:
            corrupt = [
                (x != mask_id) & ~fixed & (torch.rand(x.shape, device=x.device) < self.corruption)
                for x, mask_id in zip(noisy, self.mask_ids)
            ]
            noisy = tuple(
                torch.where(replace, torch.randint_like(x, mask_id), x)
                for x, mask_id, replace in zip(noisy, self.mask_ids, corrupt)
            )
            noisy = self._project(noisy, fixed)
        return noisy, semantic_mask, attribute_mask

    def forward(self, batch):
        """Compute the masked token and object geometry losses."""
        semantic = batch["image_semantic"]
        color, part = batch["image_color"], batch["image_part"]
        fixed = batch["fixed_mask"].bool()
        device = semantic.device
        start = torch.rand(1, device=device)
        t = torch.fmod(start + torch.linspace(0.0, 1.0, len(semantic) + 1, device=device)[:-1], 1.0)
        alpha = keep_probability(t)
        noisy, sem_mask, attr_mask = self._noise((semantic, color, part), fixed, alpha[:, None, None, None])
        fields = build_arch_fields(semantic, fixed, **self.radii)
        logits, features = self._backbone(noisy, t, batch["label"], fields)
        attrs = self._attributes(features, noisy[0], logits)

        visible_furniture = attr_mask & ~sem_mask & (semantic >= 5)
        loss = masked_cross_entropy(logits, semantic, sem_mask)
        loss = loss + self.color_weight * masked_cross_entropy(
            attrs["color"], color, visible_furniture & (color != self.factor_color_none_id)
        )
        loss = loss + self.part_weight * masked_cross_entropy(
            attrs["part"], part, visible_furniture & (part != PART_NONE)
        )
        if "inst_map" in batch:
            losses = geometry_loss(self, features, batch)
            for weight, value in zip(self.geometry_weights, losses):
                loss = loss + alpha.square().mean() * weight * value
        scale = 1.0 / (math.prod(self.data_shape) * math.log(2.0))
        return {"loss": loss * scale}

    @torch.no_grad()
    def predict_geometry(self, payload, instances, arch, fixed, labels):
        """Pool conditioned features once for all geometry heads."""
        t = torch.full((len(labels),), 0.01, device=labels.device)
        fields = build_arch_fields(arch, fixed, **self.radii)
        tokens = (payload["semantic"], payload["color"], payload["part"])
        _, features = self._backbone(tokens, t, labels, fields)
        return predict_geometry(self, features, instances)

    @torch.no_grad()
    def sample(
        self,
        batch_size,
        device,
        *,
        cond,
        boundary_tokens,
        boundary_mask,
        num_steps=None,
        temperature=1.2,
        generator=None,
        show_progress=True,
    ):
        """Generate furniture while preserving the input floor plan."""
        steps = self.timesteps if num_steps is None else num_steps
        shape = (batch_size, *self.data_shape)
        if steps < 1 or temperature <= 0:
            raise ValueError("Steps and temperature must be positive")
        if boundary_tokens.shape != shape or boundary_mask.shape != shape:
            raise ValueError("Floor plan shape does not match the model")
        fixed = boundary_mask.to(device=device, dtype=torch.bool)
        arch = boundary_tokens.to(device=device, dtype=torch.long)
        fields = build_arch_fields(arch, fixed, **self.radii)
        semantic = torch.where(fixed, arch, self.vocab_size)
        color = torch.full_like(semantic, self.factor_color_vocab_size).masked_fill(
            fixed, self.factor_color_none_id
        )
        part = torch.full_like(semantic, self.factor_part_vocab_size).masked_fill(fixed, PART_NONE)

        times = torch.tensor([math.pi / 2 * (i / steps) for i in range(steps + 1)]).cos().to(device)
        for i in tqdm(range(steps), desc="Denoising", unit="step", disable=not show_progress):
            t, s = times[i].expand(batch_size), times[i + 1].expand(batch_size)
            alpha = keep_probability(t)
            probability = (keep_probability(s) - alpha) / (1 - alpha)

            logits, _ = self._backbone((semantic, color, part), t, cond, fields)
            semantic = sample_channel(logits / temperature, semantic, self.vocab_size, probability, generator)
            logits, features = self._backbone((semantic, color, part), t, cond, fields)
            attrs = self._attributes(features, semantic, logits)
            color_logits = attribute_logits(
                attrs["color"], semantic, self.vocab_size, self.factor_color_none_id, fixed
            )
            part_logits = attribute_logits(attrs["part"], semantic, self.vocab_size, PART_NONE, fixed)
            color = sample_channel(color_logits, color, self.factor_color_vocab_size, probability, generator)
            part = sample_channel(part_logits, part, self.factor_part_vocab_size, probability, generator)
            semantic, color, part = self._project((semantic, color, part), fixed)

        semantic, color, part = project_factorized_channels(
            semantic.clamp_max(self.vocab_size - 1),
            color.clamp_max(self.factor_color_none_id),
            part.clamp_max(PART_NONE),
            boundary_mask=fixed,
            num_colors=self.factor_num_colors,
        )
        return {"semantic": semantic, "color": color, "part": part}
