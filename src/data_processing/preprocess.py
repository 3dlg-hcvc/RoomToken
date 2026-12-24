"""Convert room-level SceneState annotations into RoomTokens HDF5."""

import csv
import math
import tempfile
from pathlib import Path

import h5py
import numpy as np

from data_processing.dataset import SPLITS, validate_heights
from data_processing.layout import get_room_bounds, parse_scenestate_file
from data_processing.rasterize import NUM_ARCH, NUM_COLORS, rasterize_scene
from data_processing.room_types import ROOM_TYPE_TO_ID
from data_processing.slice_builder import (
    assign_instance_ids,
    build_instance_heights,
    build_instance_offsets,
    build_instance_orientations,
)


def preprocess(manifest, output, settings):
    """Write raster channels and per-instance attributes for each room."""
    if manifest is None:
        raise ValueError("Set manifest to the room split CSV")
    manifest = Path(manifest)
    output = Path(output)
    heights = validate_heights(settings["slice_heights_m"])
    grid = int(settings["grid_size"])
    resolution = float(settings["resolution_m"])
    if grid < 1 or not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Grid size and raster resolution must be positive")

    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"scene_id", "room_type", "split", "path"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest must contain {', '.join(sorted(required))}")
        rows = list(reader)
    if not rows or output.resolve() == manifest.resolve():
        raise ValueError("Expected a nonempty manifest and a separate output path")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".h5", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        _write_dataset(temporary, rows, manifest.parent, grid, resolution, heights)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def _write_dataset(path, rows, input_dir, grid, resolution, heights):
    scene_ids = []
    scene_indexes = {}
    room_dimensions = []
    split_indices = {split: [] for split in SPLITS}
    split_labels = {split: [] for split in SPLITS}
    with h5py.File(path, "w") as dataset:
        groups = {
            name: dataset.create_group(name) for name in ("slices", "orientations", "heights", "offsets")
        }
        for row in rows:
            scene_id, split, label = (row[key].strip() for key in ("scene_id", "split", "room_type"))
            source = (input_dir / row["path"].strip()).resolve(strict=True)
            if not scene_id or "/" in scene_id or scene_id in (".", "..") or split not in SPLITS:
                raise ValueError(f"Invalid scene or split in manifest: {scene_id!r}, {split!r}")
            labels = ("living_room", "dining_room") if label == "living_dining" else (label,)
            if any(name not in ROOM_TYPE_TO_ID for name in labels):
                raise ValueError(f"Unknown room type {label!r} for {scene_id}")
            if scene_id in scene_indexes:
                index, prior_split, prior_source = scene_indexes[scene_id]
                if split != prior_split or source != prior_source:
                    raise ValueError(f"Conflicting split or source for {scene_id}")
            else:
                index = len(scene_ids)
                scene_indexes[scene_id] = (index, split, source)
                scene_ids.append(scene_id)
                try:
                    objects, walls = parse_scenestate_file(source)
                    x_min, x_max, y_min, y_max = get_room_bounds(objects)
                    size = (x_max - x_min, y_max - y_min)
                    if any(not math.isfinite(d) or d < resolution or d > grid * resolution for d in size):
                        raise ValueError("room does not fit the configured grid and resolution")
                    ids = assign_instance_ids(objects)
                    channels = rasterize_scene(objects, walls, resolution, grid, heights, ids)
                    groups["slices"].create_dataset(scene_id, data=channels, compression="gzip")
                    for name, builder in (
                        ("orientations", build_instance_orientations),
                        ("heights", build_instance_heights),
                        ("offsets", build_instance_offsets),
                    ):
                        groups[name].create_dataset(scene_id, data=builder(objects, ids))
                except (KeyError, ValueError) as error:
                    raise ValueError(f"{scene_id}: {error}") from error
                room_dimensions.append(size)
            for name in labels:
                split_indices[split].append(index)
                split_labels[split].append(ROOM_TYPE_TO_ID[name])

        dataset.create_dataset("scene_ids", data=np.asarray(scene_ids, dtype=h5py.string_dtype()))
        dataset.create_dataset("room_dimensions", data=np.asarray(room_dimensions, dtype=np.float32))
        for split in SPLITS:
            group = dataset.create_group(split)
            group.create_dataset("indices", data=np.asarray(split_indices[split], dtype=np.int32))
            group.create_dataset("room_types", data=np.asarray(split_labels[split], dtype=np.int16))
        dataset.attrs.update(
            halfsplit=True,
            num_arch=NUM_ARCH,
            num_colors=NUM_COLORS,
            num_furn=34,
            vocab_size=209,
            semantic_vocab="threedfront_halfsplit",
            num_channels=3 * len(heights),
            num_slices=len(heights),
            slice_heights_m=heights,
            target_size=grid,
            unified_resolution=resolution,
        )
