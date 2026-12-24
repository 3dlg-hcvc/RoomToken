"""Recover geometry from RoomTokens and write SceneState files."""

import json
import math
from pathlib import Path

import numpy as np
import torch

STRUCTURAL_CATEGORIES = {"empty", "void", "wall", "door", "window", "floor"}


class ThreedFutureRetriever:
    """Find 3D-FUTURE assets by category and size."""

    def __init__(self, models: list):
        self.by_label = {}
        for model in models:
            label = self._canonical_label(model.get("label"))
            if not label or not model.get("model_jid") or "size" not in model:
                continue
            self.by_label.setdefault(label, []).append(model)

    @classmethod
    def from_json(cls, path: str | Path) -> "ThreedFutureRetriever":
        with open(path, "r", encoding="utf-8") as f:
            models = json.load(f)
        return cls(models)

    @staticmethod
    def _canonical_label(label) -> str:
        if label is None:
            return ""
        return str(label).strip().lower().replace(" ", "_").replace("-", "_")

    @staticmethod
    def _object_size_to_model_half_extents(size: list) -> np.ndarray:
        width, depth, height = [float(v) for v in size]
        return np.asarray([width / 2.0, height / 2.0, depth / 2.0], dtype=np.float32)

    def _candidates_for_label(self, label: str) -> list:
        key = self._canonical_label(label)
        exact = self.by_label.get(key, [])
        if exact:
            return exact

        return [
            model
            for model_label, models in self.by_label.items()
            if key in model_label or model_label in key
            for model in models
        ]

    def retrieve(self, label: str, size: list, mode: str) -> dict | None:
        mode = str(mode).lower()
        if mode not in {"2d", "3d"}:
            raise ValueError(f"Unsupported 3D-FUTURE retrieval mode: {mode}")

        candidates = self._candidates_for_label(label)
        if not candidates:
            return None

        query = self._object_size_to_model_half_extents(size)
        best_model = None
        best_score = float("inf")
        for model in candidates:
            model_size = np.asarray(model["size"], dtype=np.float32)
            if model_size.shape[0] < 3:
                continue
            if mode == "3d":
                score = float(np.sum((model_size[:3] - query) ** 2))
            else:
                score = float((model_size[0] - query[0]) ** 2 + (model_size[2] - query[2]) ** 2)
            if score < best_score:
                best_model = model
                best_score = score

        if best_model is None:
            return None

        model_size = [float(v) for v in best_model["size"][:3]]
        return {
            "mode": mode,
            "model_id": f"3dfModel.{best_model['model_jid']}",
            "model_jid": best_model["model_jid"],
            "model_uid": best_model.get("model_uid"),
            "label": best_model.get("label"),
            "size": model_size,
            "score": best_score,
        }

    def scale_for_object(self, object_size: list, retrieval: dict) -> list:
        query = self._object_size_to_model_half_extents(object_size)
        model_size = np.asarray(retrieval["size"], dtype=np.float32)
        eps = 1e-6
        return [
            float(query[0] / max(float(model_size[0]), eps)),
            1.0,
            float(query[2] / max(float(model_size[2]), eps)),
        ]


def _normalize_idx_to_label(idx_to_label: dict) -> dict:
    """Ensure mapping is ``{str(category_id): category_name}``."""
    if not idx_to_label:
        return {}
    first_val = next(iter(idx_to_label.values()))
    if isinstance(first_val, int):
        return {str(v): k for k, v in idx_to_label.items()}
    return dict(idx_to_label)


def _floor_element(floor_points: list) -> dict:
    return {
        "id": "floor_01",
        "type": "Floor",
        "points": floor_points,
        "roomId": "room_01",
        "depth": 0.05,
        "materials": [{"name": "surface", "texture": "default", "diffuse": "#929898"}],
    }


def extract_objects_from_slices(
    semantic_map: torch.Tensor,
    instance_map: torch.Tensor,
    orientations: dict,
    idx_to_label: dict,
    image_size: int,
    unified_resolution: float,
    slice_heights_m: list[float],
) -> list:
    """Recover object boxes from labeled height slices."""
    idx_to_label = _normalize_idx_to_label(idx_to_label)
    objects = []

    inst_ids = instance_map.unique()
    inst_ids = inst_ids[inst_ids >= 0]
    if len(slice_heights_m) != semantic_map.shape[-1]:
        raise ValueError("Slice heights must match the semantic volume")

    for iid in inst_ids:
        iid_val = iid.item()

        slice_presence = []
        all_ys, all_xs = [], []
        cat_votes: dict = {}

        for c in range(len(slice_heights_m)):
            mask_c = instance_map[:, :, c] == iid
            if not mask_c.any():
                continue
            slice_presence.append(c)
            ys, xs = torch.where(mask_c)
            all_ys.append(ys)
            all_xs.append(xs)

            cats = semantic_map[:, :, c][mask_c]
            for cat_val in cats.unique().tolist():
                cat_votes[cat_val] = cat_votes.get(cat_val, 0) + int((cats == cat_val).sum())

        if not slice_presence or not cat_votes:
            continue

        category_id = max(cat_votes, key=cat_votes.get)
        category_name = idx_to_label.get(str(category_id), f"category_{category_id}")

        if category_name.lower() in STRUCTURAL_CATEGORIES:
            continue

        all_ys_t = torch.cat(all_ys).float()
        all_xs_t = torch.cat(all_xs).float()

        y_min, y_max = all_ys_t.min().item(), all_ys_t.max().item()
        x_min, x_max = all_xs_t.min().item(), all_xs_t.max().item()

        centroid_x = (x_min + x_max) / 2.0
        centroid_y = (y_min + y_max) / 2.0

        half_px = image_size / 2.0
        pos_x = (centroid_x - half_px) * unified_resolution
        pos_y = (centroid_y - half_px) * unified_resolution

        width_2d = (x_max - x_min + 1) * unified_resolution
        depth_2d = (y_max - y_min + 1) * unified_resolution

        min_s, max_s = min(slice_presence), max(slice_presence)
        bottom_h = slice_heights_m[min_s]
        top_h = (
            (slice_heights_m[max_s] + slice_heights_m[max_s + 1]) / 2.0
            if max_s < len(slice_heights_m) - 1
            else slice_heights_m[max_s]
        )
        obj_height = max(top_h - bottom_h, 0.1)

        bottom_z = -0.05 if min_s == 0 else bottom_h

        theta = orientations.get(iid_val, 0.0)

        orient_class = int((theta * 180 / math.pi + 45) // 90) % 4
        if orient_class in (1, 3):
            size_3d = [depth_2d, width_2d, obj_height]
        else:
            size_3d = [width_2d, depth_2d, obj_height]

        cat_lower = category_name.lower()
        if "pendant" in cat_lower or "ceiling" in cat_lower:
            pos_z = 2.5
        elif "wall_lamp" in cat_lower:
            pos_z = 1.8
        else:
            pos_z = bottom_z + obj_height / 2.0

        objects.append(
            {
                "inst_id": iid_val,
                "category": category_name,
                "category_id": category_id,
                "position": [float(pos_x), float(pos_y), float(pos_z)],
                "size": [float(s) for s in size_3d],
                "orientation": float(theta),
                "slice_range": [min_s, max_s],
            }
        )

    return objects


def create_floor_polygon_from_mask(
    floor_mask: torch.Tensor | np.ndarray,
    image_size: int,
    unified_resolution: float,
) -> list:
    """Extract a floor outline from a filled 2D floor mask."""
    if torch.is_tensor(floor_mask):
        occupied = floor_mask.detach().cpu().numpy()
    else:
        occupied = np.asarray(floor_mask)
    if occupied.ndim != 2:
        raise ValueError(f"Expected 2D floor mask, got shape {occupied.shape}")
    return _create_floor_polygon_from_occupied(
        occupied,
        image_size=image_size,
        unified_resolution=unified_resolution,
        simplify=False,
    )


def _create_floor_polygon_from_occupied(
    occupied: np.ndarray,
    image_size: int,
    unified_resolution: float,
    simplify: bool,
) -> list:
    import cv2

    occupied = (occupied > 0).astype(np.uint8)

    half_m = image_size * unified_resolution / 2.0
    fallback = [
        [-half_m, half_m, -0.05],
        [half_m, half_m, -0.05],
        [half_m, -half_m, -0.05],
        [-half_m, -half_m, -0.05],
    ]

    if occupied.sum() == 0:
        return fallback

    if not simplify:
        points = _trace_pixel_cell_boundary(occupied, image_size, unified_resolution)
        if len(points) >= 3:
            return points

    contours, _ = cv2.findContours(occupied, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return fallback

    largest = max(contours, key=cv2.contourArea)
    if simplify:
        eps = 0.01 * cv2.arcLength(largest, True)
        contour = cv2.approxPolyDP(largest, eps, True)
    else:
        contour = largest

    half_px = image_size / 2.0
    points = []
    for pt in contour:
        px, py = pt[0]
        x = (float(px) - half_px) * unified_resolution
        y = (float(py) - half_px) * unified_resolution
        points.append([x, y, -0.05])

    return points if len(points) >= 3 else fallback


def _trace_pixel_cell_boundary(
    occupied: np.ndarray,
    image_size: int,
    unified_resolution: float,
) -> list:
    """Trace the exact outer boundary of occupied pixel cells."""

    h, w = occupied.shape
    outgoing: dict[tuple[float, float], list[tuple[float, float]]] = {}

    def add_edge(a: tuple[float, float], b: tuple[float, float]) -> None:
        outgoing.setdefault(a, []).append(b)

    for y in range(h):
        for x in range(w):
            if not occupied[y, x]:
                continue
            x0, x1 = float(x) - 0.5, float(x) + 0.5
            y0, y1 = float(y) - 0.5, float(y) + 0.5
            if y == 0 or not occupied[y - 1, x]:
                add_edge((x0, y0), (x1, y0))
            if x == w - 1 or not occupied[y, x + 1]:
                add_edge((x1, y0), (x1, y1))
            if y == h - 1 or not occupied[y + 1, x]:
                add_edge((x1, y1), (x0, y1))
            if x == 0 or not occupied[y, x - 1]:
                add_edge((x0, y1), (x0, y0))

    loops: list[list[tuple[float, float]]] = []
    while outgoing:
        start = next(iter(outgoing))
        current = start
        loop = [start]
        for _ in range(max(4, 4 * h * w)):
            ends = outgoing.get(current)
            if not ends:
                break
            nxt = ends.pop(0)
            if not ends:
                outgoing.pop(current, None)
            current = nxt
            if current == start:
                break
            loop.append(current)
        if len(loop) >= 3 and current == start:
            loops.append(_remove_collinear_vertices(loop))

    if not loops:
        return []
    loop = max(loops, key=lambda pts: abs(_signed_area_2d(pts)))
    half_px = image_size / 2.0
    return [
        [
            float((x - half_px) * unified_resolution),
            float((y - half_px) * unified_resolution),
            -0.05,
        ]
        for x, y in loop
    ]


def _remove_collinear_vertices(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(points) <= 3:
        return points
    out = []
    n = len(points)
    for i, point in enumerate(points):
        prev_pt = points[(i - 1) % n]
        next_pt = points[(i + 1) % n]
        incoming = (point[0] - prev_pt[0], point[1] - prev_pt[1])
        outgoing = (next_pt[0] - point[0], next_pt[1] - point[1])
        if abs(incoming[0] * outgoing[1] - incoming[1] * outgoing[0]) > 1e-8:
            out.append(point)
    return out if len(out) >= 3 else points


def _signed_area_2d(points: list[tuple[float, float]]) -> float:
    area = 0.0
    for i, point in enumerate(points):
        nxt = points[(i + 1) % len(points)]
        area += point[0] * nxt[1] - nxt[0] * point[1]
    return 0.5 * area


def _opening_ids_2d(opening_map: torch.Tensor | np.ndarray) -> np.ndarray:
    if torch.is_tensor(opening_map):
        arr = opening_map.detach().cpu().numpy()
    else:
        arr = np.asarray(opening_map)
    if arr.ndim == 2:
        return arr.astype(np.int64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or HWC opening map, got shape {arr.shape}")

    out = np.zeros(arr.shape[:2], dtype=np.int64)
    out[(arr == 1).any(axis=-1)] = 1
    out[(arr == 3).any(axis=-1)] = 3
    out[(arr == 2).any(axis=-1)] = 2
    return out


def _assign_opening_to_wall(
    points_xy: np.ndarray,
    floor_points: list,
    unified_resolution: float,
) -> tuple[int, float, float] | None:
    if points_xy.size == 0 or len(floor_points) < 2:
        return None

    best = None
    for wall_idx in range(len(floor_points)):
        p0 = np.asarray(floor_points[wall_idx][:2], dtype=np.float32)
        p1 = np.asarray(
            floor_points[(wall_idx + 1) % len(floor_points)][:2],
            dtype=np.float32,
        )
        seg = p1 - p0
        length = float(np.linalg.norm(seg))
        if length <= 1e-6:
            continue
        unit = seg / length
        proj = (points_xy - p0) @ unit
        clipped = np.clip(proj, 0.0, length)
        closest = p0 + clipped[:, None] * unit
        dist = np.linalg.norm(points_xy - closest, axis=1)
        outside = np.maximum(-proj, 0.0) + np.maximum(proj - length, 0.0)
        score = float(dist.mean() + outside.mean())
        if best is None or score < best[0]:
            best = (score, wall_idx, length, proj)

    if best is None:
        return None

    _, wall_idx, length, proj = best
    pad = 0.5 * float(unified_resolution)
    start = max(0.0, float(proj.min()) - pad)
    end = min(float(length), float(proj.max()) + pad)
    if end <= start:
        center = float(np.clip(proj.mean(), 0.0, length))
        start = max(0.0, center - pad)
        end = min(float(length), center + pad)
    return wall_idx, start, end


def create_arch_elements_from_masks(
    floor_mask: torch.Tensor | np.ndarray,
    opening_map: torch.Tensor | np.ndarray | None,
    image_size: int,
    unified_resolution: float,
) -> list:
    """Trace the floor, walls and openings."""
    import cv2

    floor_points = create_floor_polygon_from_mask(
        floor_mask,
        image_size=image_size,
        unified_resolution=unified_resolution,
    )
    elements = [_floor_element(floor_points)]
    holes_by_wall = {idx: [] for idx in range(len(floor_points))}

    if opening_map is not None and len(floor_points) >= 2:
        opening_ids = _opening_ids_2d(opening_map)
        half_px = image_size / 2.0
        for class_id, hole_type, z_min, z_max in [
            (2, "Door", -0.05, 2.0),
            (3, "Window", 0.5, 2.0),
        ]:
            mask = (opening_ids == class_id).astype(np.uint8)
            if mask.sum() == 0:
                continue
            n_labels, labels, _, _ = cv2.connectedComponentsWithStats(mask, 8)
            for label_idx in range(1, n_labels):
                ys, xs = np.where(labels == label_idx)
                if xs.size == 0:
                    continue
                points_xy = np.stack(
                    [
                        (xs.astype(np.float32) - half_px) * unified_resolution,
                        (ys.astype(np.float32) - half_px) * unified_resolution,
                    ],
                    axis=1,
                )
                assignment = _assign_opening_to_wall(
                    points_xy,
                    floor_points,
                    unified_resolution,
                )
                if assignment is None:
                    continue
                wall_idx, start, end = assignment
                hole_id = f"{hole_type.lower()}_{wall_idx}_{len(holes_by_wall[wall_idx])}"
                holes_by_wall[wall_idx].append(
                    {
                        "id": hole_id,
                        "type": hole_type,
                        "box": {"min": [start, z_min], "max": [end, z_max]},
                    }
                )

    for wall_idx in range(len(floor_points)):
        wall_id = f"wall_{wall_idx + 1:02d}"
        elements.append(
            {
                "id": wall_id,
                "type": "Wall",
                "roomId": "room_01",
                "points": [
                    floor_points[wall_idx],
                    floor_points[(wall_idx + 1) % len(floor_points)],
                ],
                "height": 3,
                "depth": 0.1,
                "materials": [{"name": "surface", "diffuse": "#888899"}],
                "holes": holes_by_wall[wall_idx],
            }
        )

    return elements


def build_scenestate(objects, elements, sample_id, color_palette, retriever=None, retrieval_mode="3d"):
    """Serialize the room and furniture as a Scene Toolkit SceneState."""
    from scipy.spatial.transform import Rotation

    entries = []
    for index, obj in enumerate(objects):
        width, depth, height = obj["size"]
        center = obj["position"]
        orientation = [1.570796251296997, 4.371138828673793e-08, obj["orientation"]]
        rotation = Rotation.from_euler("xyz", orientation)
        box_size = [width, height, depth]
        retrieval = retriever.retrieve(obj["category"], obj["size"], retrieval_mode) if retriever else None
        model = "shape.box"
        scale = box_size
        position = list(center)
        if retrieval is not None:
            model = retrieval["model_id"]
            scale = retriever.scale_for_object(obj["size"], retrieval)
            if "lamp" not in obj["category"].lower():
                position[2] -= height / 2

        matrix = np.eye(4)
        matrix[:3, :3] = rotation.as_matrix() * np.asarray(scale)
        matrix[:3, 3] = position
        entry = {
            "modelId": model,
            "id": str(index),
            "index": index,
            "transform": {
                "rows": 4,
                "cols": 4,
                "data": matrix.flatten(order="F").tolist(),
                "rotation": rotation.as_quat().tolist(),
                "translation": position,
                "scale": scale,
            },
            "class_label": obj["category"],
            "bbox": {"size": box_size, "position": center, "orientation": orientation},
        }
        if retrieval is not None:
            entry["retrieval"] = retrieval
        if obj["category"] in color_palette:
            rgb = color_palette[obj["category"]]
            entry.update(color="#{:02x}{:02x}{:02x}".format(*rgb), opacity=1)
        entries.append(entry)

    axes = {"up": [0, 0, 1], "front": [0, 1, 0]}
    architecture = {
        **axes,
        "version": "arch@1.0.2",
        "id": 0,
        "coords2d": [0, 1],
        "scaleToMeters": 1,
        "defaults": {
            "Wall": {"depth": 0.1, "extraHeight": 0.035},
            "Ceiling": {"depth": 0.05},
            "Floor": {"depth": 0.05},
        },
        "elements": elements,
        "holes": [],
        "materials": [],
        "textures": [],
        "images": [],
        "regions": [
            {
                "id": "room_01",
                "type": "Other",
                "walls": [element["id"] for element in elements if element["type"] == "Wall"],
            }
        ],
    }
    return {
        "format": "sceneState",
        "selected": [],
        "scene": {
            **axes,
            "version": "scene@1.0.2",
            "id": f"sample_{sample_id}",
            "unit": 1,
            "assetSource": ["3dfModel", "3dfTexture"],
            "arch": architecture,
            "object": entries,
            "modifications": [],
        },
    }
