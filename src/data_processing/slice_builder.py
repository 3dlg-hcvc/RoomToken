"""Build instance rasters and geometry lookup tables."""

import numpy as np

from data_processing.layout import SEMANTIC_CATEGORIES

TWO_PI = 2.0 * np.pi


def assign_instance_ids(objects: list[dict]) -> dict[int, int]:
    """Share one wall ID and assign a distinct ID to each remaining object."""
    instance_map = {}
    current_id = 1

    wall_id = current_id
    current_id += 1

    for idx, obj in enumerate(objects):
        if obj["type"] == "wall":
            instance_map[idx] = wall_id
        else:
            instance_map[idx] = current_id
            current_id += 1

    return instance_map


def quantize_rotation(rotation: float) -> int:
    """Encode a rotation angle (radians) as uint16."""
    norm = float(rotation) % TWO_PI
    return round(norm / TWO_PI * 65535) % 65536


def build_instance_orientations(
    objects: list[dict],
    instance_id_map: dict[int, int],
) -> np.ndarray:
    """Build a per-instance orientation lookup table."""
    if not instance_id_map:
        return np.zeros(1, dtype=np.uint16)

    max_id = max(instance_id_map.values())
    orientations = np.zeros(max_id + 1, dtype=np.uint16)

    for obj_idx, inst_id in instance_id_map.items():
        if obj_idx >= len(objects):
            continue
        obj = objects[obj_idx]
        if obj["type"] == "bbox":
            orientations[inst_id] = quantize_rotation(obj["rotation"])

    return orientations


def build_instance_heights(
    objects: list[dict],
    instance_id_map: dict[int, int],
) -> np.ndarray:
    """Build a per-instance height lookup table."""
    if not instance_id_map:
        return np.zeros(1, dtype=np.float32)

    max_id = max(instance_id_map.values())
    heights = np.zeros(max_id + 1, dtype=np.float32)

    for obj_idx, inst_id in instance_id_map.items():
        if obj_idx >= len(objects):
            continue
        obj = objects[obj_idx]
        if obj["type"] == "bbox":
            heights[inst_id] = obj["height"]

    return heights


def build_instance_offsets(
    objects: list[dict],
    instance_id_map: dict[int, int],
) -> np.ndarray:
    """Build a per-instance floor-offset lookup table."""
    if not instance_id_map:
        return np.zeros(1, dtype=np.float32)

    max_id = max(instance_id_map.values())
    offsets = np.zeros(max_id + 1, dtype=np.float32)

    for obj_idx, inst_id in instance_id_map.items():
        if obj_idx >= len(objects):
            continue
        obj = objects[obj_idx]
        if obj["type"] == "bbox":
            offsets[inst_id] = obj["z"] - obj["height"] / 2.0

    return offsets


def create_boundary_mask(semantic_map: np.ndarray) -> np.ndarray:
    """Create boundary mask from semantic map (walls, doors, windows)."""
    boundary_ids = [
        SEMANTIC_CATEGORIES["wall"],
        SEMANTIC_CATEGORIES["door"],
        SEMANTIC_CATEGORIES["window"],
    ]

    boundary_mask = np.zeros_like(semantic_map, dtype=np.uint8)
    for boundary_id in boundary_ids:
        boundary_mask[semantic_map == boundary_id] = 1

    return boundary_mask


def pad_to_center(array: np.ndarray, target_size: int) -> np.ndarray:
    """Pad array to target size, centering the content."""
    h, w = array.shape

    if h >= target_size and w >= target_size:
        start_h = (h - target_size) // 2
        start_w = (w - target_size) // 2
        return array[start_h : start_h + target_size, start_w : start_w + target_size]

    pad_h = max(0, target_size - h)
    pad_w = max(0, target_size - w)

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    return np.pad(array, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="constant")
