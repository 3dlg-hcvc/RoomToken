"""Export saved RoomTokens samples to SceneState JSON."""

import json
import math
from pathlib import Path

import torch

from data_processing.dataset import validate_heights
from data_processing.layout import METADATA_DIR
from mdirt.utils.scenestate import (
    ThreedFutureRetriever,
    build_scenestate,
    create_arch_elements_from_masks,
    extract_objects_from_slices,
)


def export_scenes(config):
    artifact = torch.load(config.samples, map_location="cpu", weights_only=True)
    geometry = artifact["geometry"]
    planes = validate_heights(geometry["slice_heights_m"])
    size = int(geometry["grid_size"])
    resolution = float(geometry["resolution_m"])
    geometry_source = config.geometry_source
    if size < 1 or not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Invalid sample raster geometry")
    if config.asset_catalog and config.retrieval_mode not in ("2d", "3d"):
        raise ValueError("Retrieval mode must be 2d or 3d")
    if geometry_source not in ("learned", "slices"):
        raise ValueError("Geometry source must be learned or slices")
    retriever = ThreedFutureRetriever.from_json(config.asset_catalog) if config.asset_catalog else None
    colors = json.loads((METADATA_DIR / "color_palette.json").read_text())
    labels = json.loads((METADATA_DIR / "threedfront_category_ids.json").read_text())
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    expected = (size, size, len(planes))
    for index, sample in enumerate(artifact["samples"]):
        for field in ("semantic", "instances", "architecture"):
            if sample[field].shape != expected:
                raise ValueError(f"Sample {index} has mismatched dimensions for {field}")
        if sample["floor"].shape != expected[:2]:
            raise ValueError(f"Sample {index} has mismatched floor dimensions")
        objects = extract_objects_from_slices(
            sample["semantic"],
            sample["instances"],
            sample["orientations"],
            labels,
            image_size=size,
            unified_resolution=resolution,
            slice_heights_m=planes,
        )
        valid = []
        skipped = []
        for obj in objects:
            if geometry_source == "learned":
                instance = obj["inst_id"]
                height = sample["heights"].get(instance)
                bottom = sample["offsets"].get(instance)
                if (
                    height is None
                    or not math.isfinite(height)
                    or height <= 0
                    or bottom is None
                    or not math.isfinite(bottom)
                ):
                    skipped.append(instance)
                    continue
                obj["size"][2] = height
                obj["position"][2] = bottom + height / 2
            valid.append(obj)
        elements = create_arch_elements_from_masks(sample["floor"], sample["architecture"], size, resolution)
        scene = build_scenestate(valid, elements, str(index), colors, retriever, config.retrieval_mode)
        scene["sourceSceneId"] = sample["scene_id"]
        scene["skippedInstances"] = skipped
        path = output / f"sample_{index:04d}_scenestate.json"
        path.write_text(json.dumps(scene, indent=2, allow_nan=False) + "\n")
    print(f"Saved {len(artifact['samples'])} SceneState files to {output}")
