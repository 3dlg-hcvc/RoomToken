"""Measure bounding-box collisions and walkable floor connectivity."""

import json
import math
from itertools import combinations

import cv2
import numpy as np


def _footprint(box):
    """Project a SceneState box onto the floor plane."""
    width, _, depth = box["size"]
    yaw = box["orientation"][2]
    c, s = math.cos(yaw), math.sin(yaw)
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [width / 2, depth / 2]
    return corners @ np.array([[c, s], [-s, c]]) + box["position"][:2]


def _overlap(a, b):
    """Test oriented rectangles for positive area overlap."""
    for polygon in (a, b):
        for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
            dx, dy = end - start
            axis = np.array([-dy, dx])
            length = np.linalg.norm(axis)
            if length <= 1e-12:
                continue
            axis /= length
            left, right = a @ axis, b @ axis
            if left.max() <= right.min() or right.max() <= left.min():
                return False
    return True


def colliding_objects(boxes):
    """Count each intersecting object once."""
    footprints = [_footprint(box) for box in boxes]
    heights = [(box["position"][2], box["size"][1] / 2) for box in boxes]
    collisions = set()
    for i, j in combinations(range(len(boxes)), 2):
        z1, h1 = heights[i]
        z2, h2 = heights[j]
        if min(z1 + h1, z2 + h2) <= max(z1 - h1, z2 - h2):
            continue
        if _overlap(footprints[i], footprints[j]):
            collisions.update((i, j))
    return len(collisions)


def navigability(floor, boxes):
    """Measure the largest connected share of walkable floor."""
    xy = np.asarray([point[:2] for point in floor], dtype=np.float32)
    center = xy.min(0) + (xy.max(0) - xy.min(0)) / 2
    scale = float(np.abs(xy - center).max() + 0.2)
    half = 128

    def pixel(point):
        x, y = point - center
        return int(x / scale * half) + half, int(-y / scale * half) + half

    mask = np.zeros((2 * half, 2 * half), dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray([pixel(point) for point in xy], dtype=np.int32)], 1)
    clearance = max(1, int(0.2 / scale * half))
    mask = cv2.erode(mask, np.ones((clearance, clearance), dtype=np.uint8))
    for box in boxes:
        if box["position"][2] > 2.0:
            continue
        origin = pixel(np.asarray(box["position"][:2], dtype=float))
        size = tuple(max(1, int(box["size"][i] / scale * half)) for i in (0, 2))
        angle = -math.degrees(box["orientation"][2])
        obstacle = cv2.boxPoints((origin, size, angle)).astype(np.int32)
        cv2.drawContours(mask, [obstacle], 0, 0, clearance)
        cv2.fillPoly(mask, [obstacle], 0)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    return float(areas.max() / areas.sum()) if len(areas) else 0.0


def evaluate(directory):
    """Summarize exported rooms in a directory."""
    paths = sorted(directory.glob("*_scenestate.json"))
    if not paths:
        raise ValueError(f"No SceneState files in {directory}")
    empty = total = colliding = 0
    scores = []
    for path in paths:
        scene = json.loads(path.read_text())["scene"]
        boxes = [obj["bbox"] for obj in scene["object"]]
        floor = next((e["points"] for e in scene["arch"]["elements"] if e["type"] == "Floor"), None)
        if not floor or len(floor) < 3:
            raise ValueError(f"Missing floor polygon in {path}")
        empty += int(not boxes)
        total += len(boxes)
        colliding += colliding_objects(boxes)
        scores.append(navigability(floor, boxes))
    return {
        "rooms": len(paths),
        "empty_rooms": empty,
        "objects": total,
        "colliding_objects": colliding,
        "bbox_collision_rate": colliding / total if total else None,
        "bbox_navigability": float(np.mean(scores)),
    }
