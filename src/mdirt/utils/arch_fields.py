"""Encode fixed architecture and opening clearance."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor

DEFAULT_ARCH_FIELD_CHANNELS = (
    "fixed",
    "interior",
    "fixed_empty",
    "wall",
    "door",
    "window",
    "other_arch",
    "opening",
    "door_clearance",
    "window_clearance",
    "opening_clearance",
    "door_access",
    "window_view",
    "no_place",
)


def expand_boundary_mask(boundary_mask: Tensor | None, reference: Tensor) -> Tensor | None:
    """Broadcast the fixed mask to the token shape."""

    if boundary_mask is None:
        return None
    mask = boundary_mask.to(device=reference.device, dtype=torch.bool)
    while mask.ndim < reference.ndim:
        mask = mask.unsqueeze(-1)
    if mask.shape != reference.shape:
        mask = mask.expand_as(reference)
    return mask


def build_arch_fields(
    semantic: Tensor,
    boundary_mask: Tensor | None,
    channels: Iterable[str] | None = None,
    clearance_radius_px: int = 4,
    door_access_radius_px: int | None = None,
    window_view_radius_px: int | None = None,
) -> Tensor | None:
    """Encode walls, openings and clearance masks."""

    fixed = expand_boundary_mask(boundary_mask, semantic)
    if fixed is None:
        return None

    sem = semantic.to(dtype=torch.long)
    channels = tuple(channels or DEFAULT_ARCH_FIELD_CHANNELS)
    radius = max(0, int(clearance_radius_px))
    door_radius = radius if door_access_radius_px is None else max(0, int(door_access_radius_px))
    window_radius = (
        max(0, 2 * radius) if window_view_radius_px is None else max(0, int(window_view_radius_px))
    )

    fixed_empty = fixed & (sem == 0)
    wall = fixed & (sem == 1)
    door = fixed & (sem == 2)
    window = fixed & (sem == 3)
    other_arch = fixed & (sem == 4)
    opening = door | window
    interior = ~fixed

    def _dilate_topdown(mask: Tensor, dilation_radius: int) -> Tensor:
        topdown = mask.any(dim=-1).to(dtype=torch.float32)
        if dilation_radius <= 0:
            return topdown
        kernel = 2 * dilation_radius + 1
        return F.max_pool2d(
            topdown.unsqueeze(1),
            kernel_size=kernel,
            stride=1,
            padding=dilation_radius,
        ).squeeze(1)

    door_clearance = (_dilate_topdown(door, radius) > 0).unsqueeze(-1).expand_as(fixed) & interior
    window_clearance = (_dilate_topdown(window, radius) > 0).unsqueeze(-1).expand_as(fixed) & interior
    opening_clearance = door_clearance | window_clearance
    door_access = (_dilate_topdown(door, door_radius) > 0).unsqueeze(-1).expand_as(fixed) & interior
    window_view = (_dilate_topdown(window, window_radius) > 0).unsqueeze(-1).expand_as(fixed) & interior
    no_place = opening_clearance | door_access | window_view

    field_by_name = {
        "fixed": fixed,
        "interior": interior,
        "fixed_empty": fixed_empty,
        "wall": wall,
        "door": door,
        "window": window,
        "other_arch": other_arch,
        "opening": opening,
        "door_clearance": door_clearance,
        "window_clearance": window_clearance,
        "opening_clearance": opening_clearance,
        "door_access": door_access,
        "window_view": window_view,
        "no_place": no_place,
    }
    unknown = [name for name in channels if name not in field_by_name]
    if unknown:
        valid = ", ".join(sorted(field_by_name))
        raise ValueError(f"Unknown architecture field channel(s): {unknown}. Valid: {valid}")

    fields = [field_by_name[name].to(dtype=torch.float32) for name in channels]
    return torch.stack(fields, dim=-1)
