"""Decode packed tokens and recover object instances."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from mdirt.utils.arch_fields import expand_boundary_mask

PART_BODY = 0
PART_FRONT = 1
PART_NONE = 2


def resolve_color_none_id(num_colors: int = 3, color_none_id: int | None = None) -> int:
    """Return the none-token id for an instance-color codebook."""
    return int(num_colors if color_none_id is None else color_none_id)


def halfsplit_to_factorized(
    tokens: Tensor,
    num_arch: int = 5,
    num_colors: int = 3,
    color_none_id: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Decode semantic classes, instance colors and facing directions."""
    none_id = resolve_color_none_id(num_colors, color_none_id)
    semantic = tokens.clone().long()
    color = torch.full_like(semantic, none_id)
    part = torch.full_like(semantic, PART_NONE)

    fg = semantic >= num_arch
    if fg.any():
        offset = semantic[fg] - num_arch
        per_class = num_colors * 2
        semantic[fg] = num_arch + offset // per_class
        color[fg] = (offset % per_class) // 2
        part[fg] = offset % 2

    return semantic, color, part


def valid_attribute_masks(semantic: Tensor, num_arch: int = 5) -> tuple[Tensor, Tensor]:
    """Identify background and furniture cells."""
    is_furniture = semantic.long() >= num_arch
    return ~is_furniture, is_furniture


def project_factorized_channels(
    semantic: Tensor,
    color: Tensor,
    part: Tensor,
    boundary_mask: Tensor | None = None,
    num_arch: int = 5,
    num_colors: int = 3,
    color_none_id: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Set valid attributes for each semantic class."""
    semantic = semantic.long()
    color = color.long().clone()
    part = part.long().clone()
    none_id = resolve_color_none_id(num_colors, color_none_id)

    is_bg, is_fg = valid_attribute_masks(semantic, num_arch=num_arch)
    color = torch.where(is_bg, torch.full_like(color, none_id), color)
    part = torch.where(is_bg, torch.full_like(part, PART_NONE), part)

    color = torch.where(is_fg & (color >= num_colors), torch.zeros_like(color), color)
    part = torch.where(is_fg & (part >= PART_NONE), torch.zeros_like(part), part)

    bmask = expand_boundary_mask(boundary_mask, semantic)
    if bmask is not None:
        color = torch.where(bmask, torch.full_like(color, none_id), color)
        part = torch.where(bmask, torch.full_like(part, PART_NONE), part)

    return semantic, color, part


def project_factorized_sampling_state(
    semantic: Tensor,
    color: Tensor,
    part: Tensor,
    semantic_mask_token: int,
    color_mask_token: int,
    part_mask_token: int,
    boundary_mask: Tensor | None = None,
    num_arch: int = 5,
    num_colors: int = 3,
    color_none_id: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Constrain visible attributes while preserving masks."""
    semantic = semantic.long()
    color = color.long().clone()
    part = part.long().clone()
    none_id = resolve_color_none_id(num_colors, color_none_id)

    sem_unknown = semantic == int(semantic_mask_token)
    sem_known = ~sem_unknown
    is_bg = sem_known & (semantic < num_arch)
    is_fg = sem_known & (semantic >= num_arch)

    color = torch.where(sem_unknown, torch.full_like(color, int(color_mask_token)), color)
    part = torch.where(sem_unknown, torch.full_like(part, int(part_mask_token)), part)

    color = torch.where(is_bg, torch.full_like(color, none_id), color)
    part = torch.where(is_bg, torch.full_like(part, PART_NONE), part)

    color_is_mask = color == int(color_mask_token)
    part_is_mask = part == int(part_mask_token)
    color = torch.where(is_fg & ~color_is_mask & (color >= num_colors), torch.zeros_like(color), color)
    part = torch.where(is_fg & ~part_is_mask & (part >= PART_NONE), torch.zeros_like(part), part)

    bmask = expand_boundary_mask(boundary_mask, semantic)
    if bmask is not None:
        color = torch.where(bmask, torch.full_like(color, none_id), color)
        part = torch.where(bmask, torch.full_like(part, PART_NONE), part)

    return semantic, color, part


def factorized_to_instances(
    semantic: Tensor,
    color: Tensor,
    num_arch: int = 5,
    num_colors: int = 3,
    color_none_id: int | None = None,
    min_pixels: int = 3,
    min_footprint_pixels: int = 1,
) -> Tensor:
    """Separate furniture instances by color and connectivity."""
    from scipy import ndimage

    batched = semantic.dim() == 4
    if not batched:
        semantic = semantic.unsqueeze(0)
        color = color.unsqueeze(0)

    B = semantic.shape[0]
    device = semantic.device
    none_id = resolve_color_none_id(num_colors, color_none_id)
    inst = torch.full_like(semantic, -1, dtype=torch.long)
    sem_np = semantic.detach().cpu().numpy()
    color_np = color.detach().cpu().numpy()
    struct = ndimage.generate_binary_structure(3, 1)

    for b in range(B):
        next_id = 0
        sem_b = sem_np[b]
        col_b = color_np[b]
        for sem_id in sorted(int(v) for v in np.unique(sem_b) if int(v) >= num_arch):
            for color_id in range(num_colors):
                if color_id == none_id:
                    continue
                mask = (sem_b == sem_id) & (col_b == color_id)
                if not mask.any():
                    continue
                labeled, n_comp = ndimage.label(mask, structure=struct)
                for comp_id in range(1, n_comp + 1):
                    comp = labeled == comp_id
                    if int(comp.sum()) < min_pixels:
                        continue
                    if int(comp.any(axis=-1).sum()) < min_footprint_pixels:
                        continue
                    inst[b][torch.from_numpy(comp).to(device)] = next_id
                    next_id += 1

    if not batched:
        inst = inst.squeeze(0)
    return inst


def estimate_orientations_from_factorized(
    semantic: Tensor,
    color: Tensor,
    part: Tensor,
    inst_map: Tensor,
    snap_to_axis_aligned: bool = False,
) -> dict:
    """Estimate yaw from body and front regions."""
    if semantic.dim() == 3:
        semantic = semantic.unsqueeze(0)
        color = color.unsqueeze(0)
        part = part.unsqueeze(0)
        inst_map = inst_map.unsqueeze(0)

    predictions = {}
    B = semantic.shape[0]
    for b in range(B):
        ids = torch.unique(inst_map[b])
        ids = ids[ids >= 0]
        for iid in ids:
            mask = inst_map[b] == iid
            body = mask & (part[b] == PART_BODY)
            front = mask & (part[b] == PART_FRONT)
            if body.sum() == 0 or front.sum() == 0:
                continue
            by, bx, _ = torch.where(body)
            fy, fx, _ = torch.where(front)
            body_centroid = torch.stack([bx.float().mean(), by.float().mean()])
            front_centroid = torch.stack([fx.float().mean(), fy.float().mean()])
            delta = front_centroid - body_centroid
            centroid_dist = float(torch.linalg.norm(delta).item())
            if centroid_dist < 1e-4:
                continue
            yy, xx, _ = torch.where(mask)
            coords = torch.stack([xx.float(), yy.float()], dim=1)
            if coords.shape[0] < 2:
                continue

            span_x = float((xx.max() - xx.min()).item()) if xx.numel() else 0.0
            span_y = float((yy.max() - yy.min()).item()) if yy.numel() else 0.0
            candidate_axes = [
                (torch.tensor([1.0, 0.0], device=delta.device, dtype=delta.dtype), span_x),
                (torch.tensor([0.0, 1.0], device=delta.device, dtype=delta.dtype), span_y),
            ]
            best_axis = None
            best_alignment = -1.0
            best_span = 0.0
            for axis, span in candidate_axes:
                alignment = float(torch.abs(torch.dot(axis, delta)).item())
                if alignment > best_alignment or (
                    abs(alignment - best_alignment) <= 1e-6 and span > best_span
                ):
                    best_axis = axis
                    best_alignment = alignment
                    best_span = span
            if best_axis is None or best_alignment < 1e-4 or best_span < 1.0:
                continue

            axis = best_axis
            if torch.dot(axis, delta) < 0:
                axis = -axis

            theta = torch.atan2(axis[0], -axis[1]) % (2.0 * math.pi)
            theta_val = float(theta.item())
            if snap_to_axis_aligned:
                theta_val = snap_angle_to_axis_aligned(theta_val)
            key = (b, int(iid.item()))
            predictions[key] = theta_val

    return predictions


def snap_angle_to_axis_aligned(theta: float) -> float:
    """Snap a yaw angle in radians to the nearest cardinal direction."""
    quarter_turn = math.pi / 2.0
    return float((round(float(theta) / quarter_turn) * quarter_turn) % (2.0 * math.pi))


def snap_orientation_predictions(orientations: dict) -> dict:
    """Return a copy of an orientation dict with all yaws snapped to 90 degrees."""
    return {key: snap_angle_to_axis_aligned(theta) for key, theta in orientations.items()}
