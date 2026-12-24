"""Load architecture-only conditions from a dataset split."""

import h5py
import numpy as np
import torch

from data_processing.dataset import SPLITS
from mdirt.data_modules.multi_slice import compute_fixed_mask
from mdirt.utils.factorized_tokens import halfsplit_to_factorized


def load_conditions(path, split, index, count, geometry):
    """Load rooms in split order and hide interior furniture tokens."""
    if split not in SPLITS or index < 0 or count < 1:
        raise ValueError("Choose a valid split, nonnegative index, and positive sample count")
    height_count = len(geometry["slice_heights_m"])
    size = geometry["grid_size"]
    conditions = []
    with h5py.File(path, "r") as dataset:
        rows = dataset[split]
        indexes = rows["indices"]
        if index + count > len(indexes):
            raise ValueError(
                f"Requested rooms {index} through {index + count - 1}; {split} has {len(indexes)}"
            )
        for row in range(index, index + count):
            scene_id = dataset["scene_ids"].asstr()[int(indexes[row])]
            slices = dataset["slices"][scene_id]
            if slices.shape != (3 * height_count, size, size):
                raise ValueError(f"Unexpected slice dimensions for {scene_id}")
            packed = slices[:height_count].astype(np.int64)
            native = halfsplit_to_factorized(torch.from_numpy(packed))[0]
            fixed = torch.from_numpy(compute_fixed_mask(packed)).bool()
            conditions.append(
                {
                    "scene_id": scene_id,
                    "label": int(rows["room_types"][row]),
                    "architecture": torch.where(fixed, native, 0).permute(1, 2, 0),
                    "fixed": fixed.permute(1, 2, 0),
                    "floor": ((~fixed) | (native == 4)).any(dim=0),
                }
            )
    return conditions


def stack_conditions(conditions, device):
    """Batch architecture tokens, masks and room labels."""
    return (
        torch.stack([row["architecture"] for row in conditions]).to(device),
        torch.stack([row["fixed"] for row in conditions]).to(device),
        torch.tensor([row["label"] for row in conditions], device=device),
    )
