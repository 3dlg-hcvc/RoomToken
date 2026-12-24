"""Read and write the geometry metadata shared by all workflow stages."""

import h5py
import numpy as np

SPLITS = ("train", "val", "test")
DEFAULT_SLICE_HEIGHTS_M = (0.02, 0.45, 0.80, 1.20, 1.60, 2.00, 2.40, 2.70)


def validate_heights(values, count=None):
    """Return strictly increasing plane heights in metres."""
    if values is None:
        raise ValueError("Slice heights are missing")
    heights = np.asarray(list(values), dtype=float)
    if (
        heights.ndim != 1
        or not heights.size
        or not np.all(np.isfinite(heights))
        or np.any(heights < 0)
        or np.any(np.diff(heights) <= 0)
    ):
        raise ValueError("Slice heights must be finite, non-negative, and strictly increasing")
    if count is not None and len(heights) != count:
        raise ValueError(f"Expected {count} slice heights, got {len(heights)}")
    return heights.tolist()


def dataset_geometry(path):
    """Read the raster size, metres per pixel, and slice planes."""
    with h5py.File(path, "r") as dataset:
        if (
            not dataset.attrs.get("halfsplit")
            or dataset.attrs.get("num_arch") != 5
            or dataset.attrs.get("num_colors") != 3
            or dataset.attrs.get("vocab_size") != 209
        ):
            raise ValueError("Expected a 3D-FRONT RoomTokens dataset")
        if not len(dataset["scene_ids"]):
            raise ValueError("RoomTokens dataset is empty")
        first_id = dataset["scene_ids"].asstr()[0]
        channels, height, width = dataset["slices"][first_id].shape
        grid = int(dataset.attrs["target_size"])
        if not channels or channels % 3 or (height, width) != (grid, grid):
            raise ValueError(f"Invalid slice dimensions for {first_id}")
        count = channels // 3
        if int(dataset.attrs.get("num_slices", count)) != count:
            raise ValueError("Slice count metadata does not match the stored channels")
        planes = dataset.attrs.get("slice_heights_m")
        if planes is None:
            planes = DEFAULT_SLICE_HEIGHTS_M
        heights = validate_heights(planes, count)
        resolution = float(dataset.attrs["unified_resolution"])
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("Dataset resolution must be positive and finite")
        return {"grid_size": grid, "resolution_m": resolution, "slice_heights_m": heights}
