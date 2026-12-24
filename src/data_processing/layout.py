"""Parse 3D-FRONT rooms and rasterize their geometry."""

import json
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
METADATA_DIR = _REPO_ROOT / "metadata" / "semantic_map"


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"mapping file not found: {path}")
    with open(path, "r") as f:
        return json.load(f)


SEMANTIC_CATEGORIES = _load_json(METADATA_DIR / "threedfront_category_ids.json")
OBJECT_CATEGORY_MAPPING = _load_json(METADATA_DIR / "threedfront_object_category_mapping.json")


def parse_scenestate_file(filepath: str) -> tuple[list[dict], dict[str, dict]]:
    """Read room objects and walls from a 3D-FRONT SceneState."""
    with open(filepath, "r") as f:
        data = json.load(f)

    scene = data["scene"]
    arch = scene["arch"]

    objects: list[dict] = []
    walls: dict[str, dict] = {}
    wall_counter = 0

    for element in arch.get("elements", []):
        if element["type"] != "Wall":
            continue

        pts = element["points"]
        if len(pts) < 2:
            continue

        wall_id = f"wall_{wall_counter}"
        wall_counter += 1

        x1, y1, z1 = pts[0][0], pts[0][1], pts[0][2]
        x2, y2, z2 = pts[1][0], pts[1][1], pts[1][2]
        wall_height = element.get("height", 3.0)
        z_offset = min(z1, z2)

        wall_obj = {
            "type": "wall",
            "wall_id": wall_id,
            "x1": x1,
            "y1": y1,
            "z1": z1,
            "x2": x2,
            "y2": y2,
            "z2": z2,
            "height": wall_height,
            "z_offset": z_offset,
        }
        walls[wall_id] = wall_obj
        objects.append(wall_obj)

        wall_dx = x2 - x1
        wall_dy = y2 - y1
        wall_len = np.sqrt(wall_dx**2 + wall_dy**2)
        if wall_len < 1e-6:
            continue
        nx, ny = wall_dx / wall_len, wall_dy / wall_len

        for hole in element.get("holes", []):
            hole_type = hole["type"].lower()
            box = hole["box"]
            along_min, z_min_h = box["min"][0], box["min"][1]
            along_max, z_max_h = box["max"][0], box["max"][1]

            hole_width = along_max - along_min
            hole_height = z_max_h - z_min_h
            center_along = (along_min + along_max) / 2.0
            center_z = (z_min_h + z_max_h) / 2.0

            cx = x1 + center_along * nx
            cy = y1 + center_along * ny

            hole_obj = {
                "type": hole_type,
                "wall_id": wall_id,
                "x": cx,
                "y": cy,
                "z": center_z,
                "width": hole_width,
                "height": hole_height,
            }
            objects.append(hole_obj)

    for obj in scene.get("object", []):
        label = obj.get("class_label", "unknown")
        bbox = obj.get("bbox", {})
        position = bbox.get("position", [0, 0, 0])
        size = bbox.get("size", [0, 0, 0])
        orientation = bbox.get("orientation", [0, 0, 0])

        z_center = position[2] + size[2] / 2.0

        bbox_obj = {
            "type": "bbox",
            "object_type": label,
            "x": position[0],
            "y": position[1],
            "z": z_center,
            "rotation": orientation[2],
            "length": size[0],
            "width": size[1],
            "height": size[2],
        }
        objects.append(bbox_obj)

    return objects, walls


def get_semantic_id(obj_type: str) -> int:
    """Map object type to semantic ID using the category mapping."""
    obj_type_lower = obj_type.lower()

    if obj_type_lower in OBJECT_CATEGORY_MAPPING:
        mapped_category = OBJECT_CATEGORY_MAPPING[obj_type_lower]
        if mapped_category in SEMANTIC_CATEGORIES:
            return SEMANTIC_CATEGORIES[mapped_category]

    if obj_type_lower in SEMANTIC_CATEGORIES:
        return SEMANTIC_CATEGORIES[obj_type_lower]

    return SEMANTIC_CATEGORIES.get("decoration", 19)


def is_object_at_height(obj: dict, height: float, tolerance: float = 0.1) -> bool:
    """Check if an object intersects with the given height."""
    if obj["type"] == "wall":
        z_min = obj["z_offset"]
        z_max = obj["z_offset"] + obj["height"]
        return z_min <= height <= z_max

    elif obj["type"] in ["door", "window"]:
        z_min = obj["z"] - obj["height"] / 2
        z_max = obj["z"] + obj["height"] / 2
        return z_min <= height <= z_max

    elif obj["type"] == "bbox":
        z_min = obj["z"] - obj["height"] / 2
        z_max = obj["z"] + obj["height"] / 2
        return z_min - tolerance <= height <= z_max + tolerance

    return False


def get_room_bounds(objects: list[dict]) -> tuple[float, float, float, float]:
    """Calculate the bounding box of the entire room."""
    all_x = []
    all_y = []

    for obj in objects:
        if obj["type"] == "wall":
            all_x.extend([obj["x1"], obj["x2"]])
            all_y.extend([obj["y1"], obj["y2"]])
        elif obj["type"] in ("door", "window", "bbox"):
            all_x.append(obj["x"])
            all_y.append(obj["y"])

    if not all_x or not all_y:
        return -5, 5, -5, 5

    margin = 0.5
    return (min(all_x) - margin, max(all_x) + margin, min(all_y) - margin, max(all_y) + margin)


def get_line_points(x1: int, y1: int, x2: int, y2: int) -> list[tuple[int, int]]:
    """Bresenham's line algorithm."""
    points = []
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1
    err = dx - dy

    x, y = x1, y1
    while True:
        points.append((x, y))
        if x == x2 and y == y2:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy

    return points


def point_in_polygon(x: int, y: int, vertices: list[tuple[int, int]]) -> bool:
    """Check if point (x, y) is inside polygon defined by vertices."""
    n = len(vertices)
    inside = False

    p1x, p1y = vertices[0]
    for i in range(1, n + 1):
        p2x, p2y = vertices[i % n]
        if min(p1y, p2y) < y <= max(p1y, p2y) and x <= max(p1x, p2x):
            x_intersection = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
            if x <= x_intersection:
                inside = not inside
        p1x, p1y = p2x, p2y

    return inside


def fill_polygon(
    image: np.ndarray, vertices: list[tuple[int, int]], value: int, preserve_walls: bool = False
):
    """Fill a polygon defined by vertices with a given value."""
    if len(vertices) < 3:
        return

    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    x_min, x_max = max(0, min(xs)), min(image.shape[1] - 1, max(xs))
    y_min, y_max = max(0, min(ys)), min(image.shape[0] - 1, max(ys))

    architectural_ids = {1, 2, 3}

    for y in range(y_min, y_max + 1):
        for x in range(x_min, x_max + 1):
            if preserve_walls and image[y, x] in architectural_ids:
                continue
            if point_in_polygon(x, y, vertices):
                image[y, x] = value


def rasterize_wall(image: np.ndarray, wall: dict, value: int, x_min: float, y_min: float, resolution: float):
    """Draw a one-pixel wall segment."""
    x1_px = round((wall["x1"] - x_min) / resolution)
    y1_px = round((wall["y1"] - y_min) / resolution)
    x2_px = round((wall["x2"] - x_min) / resolution)
    y2_px = round((wall["y2"] - y_min) / resolution)

    points = get_line_points(x1_px, y1_px, x2_px, y2_px)
    for px, py in points:
        if 0 <= py < image.shape[0] and 0 <= px < image.shape[1]:
            image[py, px] = value


def rasterize_door_window(
    image: np.ndarray,
    obj: dict,
    walls: dict[str, dict],
    value: int,
    x_min: float,
    y_min: float,
    resolution: float,
):
    """Rasterize a door or window along a wall."""
    wall_id = obj.get("wall_id")
    if not wall_id or wall_id not in walls:
        x_px = round((obj["x"] - x_min) / resolution)
        y_px = round((obj["y"] - y_min) / resolution)

        if 0 <= y_px < image.shape[0] and 0 <= x_px < image.shape[1]:
            image[y_px, x_px] = value
        return

    wall = walls[wall_id]
    wall_x1, wall_y1 = wall["x1"], wall["y1"]
    wall_x2, wall_y2 = wall["x2"], wall["y2"]

    wall_dx = wall_x2 - wall_x1
    wall_dy = wall_y2 - wall_y1
    wall_length = np.sqrt(wall_dx**2 + wall_dy**2)

    if wall_length < 1e-6:
        return

    wall_nx = wall_dx / wall_length
    wall_ny = wall_dy / wall_length

    door_width = obj["width"]

    cx = obj["x"]
    cy = obj["y"]

    half_width = door_width / 2
    start_x = cx - half_width * wall_nx
    start_y = cy - half_width * wall_ny
    end_x = cx + half_width * wall_nx
    end_y = cy + half_width * wall_ny

    start_px = round((start_x - x_min) / resolution)
    start_py = round((start_y - y_min) / resolution)
    end_px = round((end_x - x_min) / resolution)
    end_py = round((end_y - y_min) / resolution)

    points = get_line_points(start_px, start_py, end_px, end_py)
    for px, py in points:
        if 0 <= py < image.shape[0] and 0 <= px < image.shape[1]:
            image[py, px] = value


def rasterize_bbox(
    image: np.ndarray,
    bbox: dict,
    value: int,
    x_min: float,
    y_min: float,
    resolution: float,
    preserve_walls: bool = True,
):
    """Draw a rotated furniture footprint."""
    cx = bbox["x"]
    cy = bbox["y"]
    length = bbox["length"]
    width = bbox["width"]
    rotation = bbox["rotation"]

    cos_r = np.cos(rotation)
    sin_r = np.sin(rotation)

    corners = np.array(
        [
            [-length / 2, -width / 2],
            [length / 2, -width / 2],
            [length / 2, width / 2],
            [-length / 2, width / 2],
        ]
    )

    rotated_corners = []
    for corner in corners:
        x_rot = corner[0] * cos_r - corner[1] * sin_r + cx
        y_rot = corner[0] * sin_r + corner[1] * cos_r + cy
        rotated_corners.append((x_rot, y_rot))

    pixel_corners = []
    for x, y in rotated_corners:
        x_px = int((x - x_min) / resolution)
        y_px = int((y - y_min) / resolution)
        pixel_corners.append((x_px, y_px))

    fill_polygon(image, pixel_corners, value, preserve_walls=preserve_walls)


def create_slice(
    objects: list[dict],
    walls: dict[str, dict],
    height: float,
    resolution: float,
    *,
    instance_ids: dict[int, int] | None = None,
    preserve_walls: bool = False,
) -> np.ndarray:
    """Rasterize semantic or instance IDs at one height."""
    x_min, x_max, y_min, y_max = get_room_bounds(objects)
    shape = (int((y_max - y_min) / resolution), int((x_max - x_min) / resolution))
    image = np.zeros(shape, dtype=np.uint8 if instance_ids is None else np.uint16)
    visible = [(i, obj) for i, obj in enumerate(objects) if is_object_at_height(obj, height)]

    for i, obj in visible:
        if obj["type"] == "wall":
            value = SEMANTIC_CATEGORIES["wall"] if instance_ids is None else instance_ids[i]
            rasterize_wall(image, obj, value, x_min, y_min, resolution)

    for i, obj in visible:
        if obj["type"] == "bbox":
            value = get_semantic_id(obj["object_type"]) if instance_ids is None else instance_ids[i]
            rasterize_bbox(image, obj, value, x_min, y_min, resolution, preserve_walls)

    for i, obj in visible:
        if obj["type"] in ("door", "window"):
            value = SEMANTIC_CATEGORIES[obj["type"]] if instance_ids is None else instance_ids[i]
            rasterize_door_window(image, obj, walls, value, x_min, y_min, resolution)

    return image
