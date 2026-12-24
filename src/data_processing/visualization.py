"""Render RoomTokens slices."""

import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from data_processing.dataset import dataset_geometry
from data_processing.layout import METADATA_DIR, SEMANTIC_CATEGORIES
from data_processing.room_types import ID_TO_ROOM_TYPE
from mdirt.utils.factorized_tokens import halfsplit_to_factorized


def preview_processed_scene(
    data_path: Path,
    output: Path,
    split: str,
    index: int,
) -> str:
    """Preview the stored 2D slices for one room."""
    geometry = dataset_geometry(data_path)
    heights = geometry["slice_heights_m"]
    size = geometry["grid_size"]
    with h5py.File(data_path, "r") as dataset:
        indices = dataset[f"{split}/indices"]
        if not 0 <= index < len(indices):
            raise ValueError(f"Room index {index} is outside {split} ({len(indices)} rooms)")
        scene_id = dataset["scene_ids"].asstr()[indices[index]]
        room_type = ID_TO_ROOM_TYPE[dataset[f"{split}/room_types"][index]]
        data = dataset[f"slices/{scene_id}"][:]
        num_colors = int(dataset.attrs["num_colors"])
        num_arch = int(dataset.attrs["num_arch"])
        if data.shape != (3 * len(heights), size, size):
            raise ValueError(f"Unexpected slice dimensions for {scene_id}")

    tokens, boundary, instances = np.split(data, 3)
    if not np.isin(boundary, [0, 1]).all():
        raise ValueError(f"Boundary masks must be binary for {scene_id}")
    fields = halfsplit_to_factorized(torch.from_numpy(tokens.astype(np.int64)), num_arch, num_colors)
    semantic, color, facing = (field.numpy() for field in fields)
    instance_ids, instance_indices = np.unique(instances, return_inverse=True)
    instance_colors = np.random.default_rng(42).uniform(0.2, 0.9, (len(instance_ids), 3))
    instance_colors[instance_ids == 0] = 0.98
    extra_rows = [
        ("Boundary mask", boundary, ListedColormap(["#fafafa", "#252525"])),
        ("Instance ID", instance_indices.reshape(instances.shape), ListedColormap(instance_colors)),
    ]
    name = room_type.replace("_", " ").title()
    title = f"{name} · {split} [{index}] · {size} × {size} · {geometry['resolution_m']:.4g} m/pixel"
    render_roomtokens(semantic, color, facing, heights, num_colors, output, title, extra_rows)
    return scene_id


def render_roomtokens(semantic, color, facing, heights, num_colors, output, title, extra_rows=()):
    """Render token arrays in slice-first order with a shared semantic legend."""
    labels = SEMANTIC_CATEGORIES
    rgb = json.loads((METADATA_DIR / "color_palette.json").read_text())
    colors = [rgb[name] for name in sorted(labels, key=labels.get)]
    semantic_cmap = ListedColormap(np.asarray(colors) / 255)
    present_ids = np.unique(semantic)
    if not np.isin(present_ids, list(labels.values())).all():
        raise ValueError(f"Unknown semantic IDs in {title}")

    color_values = plt.get_cmap("tab20")(np.arange(num_colors) % 20)
    rows = [
        ("Semantic", semantic, semantic_cmap),
        ("Instance color", color, ListedColormap([*color_values, "#fafafa"])),
        ("Facing\nGray: body\nOrange: front", facing, ListedColormap(["#777777", "#f08c32", "#fafafa"])),
        *extra_rows,
    ]
    figure, axes = plt.subplots(
        len(rows),
        len(heights),
        squeeze=False,
        figsize=(max(7, 1.9 * len(heights) + 1.5), 2 * len(rows)),
    )
    try:
        figure.suptitle(title)
        for row_index, (label, values, cmap) in enumerate(rows):
            for slice_index, height in enumerate(heights):
                axis = axes[row_index, slice_index]
                axis.imshow(
                    values[slice_index],
                    cmap=cmap,
                    vmin=-0.5,
                    vmax=cmap.N - 0.5,
                    origin="lower",
                    interpolation="nearest",
                )
                axis.set(xticks=[], yticks=[])
                if row_index == 0:
                    axis.set_title(f"{height:.3g} m")
                if slice_index == 0:
                    axis.set_ylabel(label)

        handles = [
            Patch(facecolor=semantic_cmap(idx), label=name.replace("_", " "))
            for name, idx in labels.items()
            if idx in present_ids
        ]
        legend_columns = min(max(3, len(heights) + 1), 8)
        legend_rows = (len(handles) + legend_columns - 1) // legend_columns
        figure.legend(handles=handles, loc="lower center", ncol=legend_columns, fontsize=8)
        figure.tight_layout(rect=(0, 0.03 * legend_rows, 1, 1))
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=140)
    finally:
        plt.close(figure)
