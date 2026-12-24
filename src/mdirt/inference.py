"""Sample RoomTokens and predict geometry from fixed architecture."""

from pathlib import Path

import torch

from data_processing.dataset import dataset_geometry
from mdirt.models.training import MDiRTModule
from mdirt.utils.conditioning import load_conditions, stack_conditions
from mdirt.utils.factorized_tokens import (
    estimate_orientations_from_factorized,
    factorized_to_instances,
    snap_orientation_predictions,
)


def recover_attributes(model, payload, instances, arch, fixed, labels):
    """Predict yaw, height, and offset from generated factors and fixed architecture."""
    semantic, color, part = (payload[key] for key in ("semantic", "color", "part"))
    attributes = model.predict_geometry(payload, instances, arch, fixed, labels)
    orientations = snap_orientation_predictions(attributes["orientations"])
    orientations.update(
        estimate_orientations_from_factorized(semantic, color, part, instances, snap_to_axis_aligned=True)
    )
    attributes["orientations"] = orientations
    return attributes


@torch.inference_mode()
def infer(config):
    """Save samples and object geometry for the selected rooms."""
    if not config.data_path:
        raise ValueError("Set data_path to a processed RoomTokens HDF5 file")
    if config.batch_size < 1 or config.num_steps < 1 or config.temperature <= 0:
        raise ValueError("Batch size, sampling steps, and temperature must be positive")
    device = torch.device(config.device)
    checkpoint = torch.load(config.checkpoint, map_location="cpu", weights_only=True)
    module = MDiRTModule(**checkpoint["hyper_parameters"])
    weights = checkpoint["state_dict"] | checkpoint.get("ema_shadow", {})
    module.load_state_dict(weights, strict=True)
    del checkpoint, weights
    module.eval().to(device)
    model = module.model
    geometry = dataset_geometry(config.data_path)
    if geometry != module.geometry:
        raise ValueError("Conditioning dataset geometry does not match the checkpoint")
    conditions = load_conditions(config.data_path, config.split, config.index, config.num_samples, geometry)
    output = {"geometry": geometry, "samples": []}
    generator = torch.Generator(device=device).manual_seed(config.seed)
    torch.manual_seed(config.seed)
    for start in range(0, len(conditions), config.batch_size):
        rows = conditions[start : start + config.batch_size]
        arch, fixed, labels = stack_conditions(rows, device)
        payload = model.sample(
            len(rows),
            device,
            cond=labels,
            num_steps=config.num_steps,
            temperature=config.temperature,
            generator=generator,
            boundary_tokens=arch,
            boundary_mask=fixed,
        )
        semantic, color, part = (payload[key] for key in ("semantic", "color", "part"))
        if not torch.equal(semantic[fixed], arch[fixed]):
            raise RuntimeError("Sample changed a fixed architecture token")
        instances = factorized_to_instances(
            semantic,
            color,
            num_colors=model.factor_num_colors,
            color_none_id=model.factor_color_none_id,
            min_pixels=3,
            min_footprint_pixels=8,
        )
        attributes = recover_attributes(model, payload, instances, arch, fixed, labels)
        factors = {"semantic": semantic, "color": color, "part": part, "instances": instances}
        for index, condition in enumerate(rows):
            output["samples"].append(
                {
                    **condition,
                    **{name: value[index].cpu() for name, value in factors.items()},
                    **{
                        name: {iid: float(value) for (batch, iid), value in values.items() if batch == index}
                        for name, values in attributes.items()
                    },
                }
            )
    target = Path(config.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, target)
    print(f"Saved {len(conditions)} samples to {target}")
