"""Rasterize semantic classes, instance colors, and facing at each height."""

from collections import defaultdict

import numpy as np

from data_processing.layout import (
    SEMANTIC_CATEGORIES,
    create_slice,
    get_room_bounds,
    get_semantic_id,
    is_object_at_height,
)
from data_processing.slice_builder import create_boundary_mask, pad_to_center

NUM_ARCH = 5
NUM_COLORS = 3
NUM_FURNITURE = len(SEMANTIC_CATEGORIES) - NUM_ARCH
NO_FRONT = {
    "ceiling_lamp",
    "pendant_lamp",
    "chandelier",
    "ceiling_light",
    "stool",
    "round_end_table",
    "corner_side_table",
}


def rasterize_scene(objects, walls, resolution, target_size, heights, instance_ids):
    """Return packed tokens, boundary masks, and instance IDs in channel order."""
    semantics = []
    boundaries = []
    instances = []
    for height in heights:
        semantic = create_slice(objects, walls, height, resolution)
        architecture = create_slice(objects, walls, height, resolution, preserve_walls=True)
        instance = create_slice(objects, walls, height, resolution, instance_ids=instance_ids)
        semantics.append(pad_to_center(semantic, target_size))
        boundaries.append(create_boundary_mask(pad_to_center(architecture, target_size)))
        instances.append(pad_to_center(instance, target_size))

    semantic = np.stack(semantics)
    instance = np.stack(instances)
    colors = _color_instances(semantic, instance)
    packed = _paint_facing(semantic, colors, objects, walls, resolution, heights, target_size)
    return np.concatenate((packed, np.stack(boundaries), instance)).astype(np.uint16)


def _color_instances(semantic, instances):
    """Greedily color touching instances of the same semantic class."""
    neighbors = defaultdict(lambda: defaultdict(set))
    for a, b in ((np.s_[:, :, :-1], np.s_[:, :, 1:]), (np.s_[:, :-1, :], np.s_[:, 1:, :])):
        left, right = instances[a], instances[b]
        classes = semantic[a]
        touching = (
            (classes == semantic[b]) & (classes >= NUM_ARCH) & (left > 0) & (right > 0) & (left != right)
        )
        for category, first, second in zip(classes[touching], left[touching], right[touching]):
            neighbors[category][first].add(second)
            neighbors[category][second].add(first)

    sizes = np.bincount(instances.ravel())
    assigned = {}
    for category in np.unique(semantic):
        if category < NUM_ARCH:
            continue
        ids = {int(value) for value in np.unique(instances[semantic == category]) if value}
        for instance in sorted(ids, key=lambda value: -sizes[value]):
            used = {assigned[other] for other in neighbors[category][instance] if other in assigned}
            assigned[instance] = next((color for color in range(NUM_COLORS) if color not in used), 0)
    lookup = np.zeros(len(sizes), dtype=np.uint16)
    for instance, color in assigned.items():
        lookup[instance] = color
    return lookup[instances]


def _paint_facing(semantic, colors, objects, walls, resolution, heights, size):
    """Mark the half facing along the furniture's negative local Y axis."""
    x_min, x_max, y_min, y_max = get_room_bounds(objects)
    pad_x = (size - int((x_max - x_min) / resolution)) // 2
    pad_y = (size - int((y_max - y_min) / resolution)) // 2
    furniture = semantic >= NUM_ARCH
    packed = semantic.astype(np.int32)
    packed[furniture] = NUM_ARCH + (semantic[furniture] - NUM_ARCH) * NUM_COLORS + colors[furniture]
    last_colored_token = NUM_ARCH + NUM_FURNITURE * NUM_COLORS - 1
    for box in objects:
        if box["type"] != "bbox":
            continue
        category = get_semantic_id(box["object_type"])
        if category < NUM_ARCH:
            continue
        length, width = box["length"], box["width"]
        center = np.asarray([box["x"], box["y"]])
        half_diagonal = 0.5 * np.hypot(length, width) / resolution + 2
        center_x = (center[0] - x_min) / resolution + pad_x
        center_y = (center[1] - y_min) / resolution + pad_y
        left, right = (
            max(0, int(np.floor(center_x - half_diagonal))),
            min(size, int(np.ceil(center_x + half_diagonal))),
        )
        low, high = (
            max(0, int(np.floor(center_y - half_diagonal))),
            min(size, int(np.ceil(center_y + half_diagonal))),
        )
        if left >= right or low >= high:
            continue
        ys, xs = np.meshgrid(np.arange(low, high), np.arange(left, right), indexing="ij")
        dx = (xs - pad_x) * resolution + x_min - center[0]
        dy = (ys - pad_y) * resolution + y_min - center[1]
        cos_yaw, sin_yaw = np.cos(box["rotation"]), np.sin(box["rotation"])
        local_x = cos_yaw * dx + sin_yaw * dy
        local_y = -sin_yaw * dx + cos_yaw * dy
        inside = (np.abs(local_x) <= length / 2 + 0.5 * resolution) & (
            np.abs(local_y) <= width / 2 + 0.5 * resolution
        )
        front = local_y < 0
        if min(length, width) < 2 * resolution:
            if box["object_type"] in NO_FRONT:
                front = np.zeros_like(inside)
            elif _distance_to_wall(center, walls) > 4 * resolution:
                front = np.ones_like(inside)
        for plane, height in enumerate(heights):
            if is_object_at_height(box, height):
                region = np.s_[plane, low:high, left:right]
                tile = packed[region]
                colored_tokens = np.minimum(tile, last_colored_token) - NUM_ARCH
                belongs = (
                    inside & (colored_tokens >= 0) & (colored_tokens // NUM_COLORS + NUM_ARCH == category)
                )
                body_tokens = NUM_ARCH + (category - NUM_ARCH) * (2 * NUM_COLORS)
                tile[belongs] = body_tokens + 2 * (colored_tokens[belongs] % NUM_COLORS) + front[belongs]
    return packed


def _distance_to_wall(center, walls):
    nearest = float("inf")
    for wall in walls.values():
        start = np.asarray([wall["x1"], wall["y1"]])
        vector = np.asarray([wall["x2"], wall["y2"]]) - start
        length_squared = float(vector @ vector)
        if length_squared > 1e-9:
            fraction = np.clip((center - start) @ vector / length_squared, 0, 1)
            nearest = min(nearest, float(np.linalg.norm(start + fraction * vector - center)))
    return nearest
