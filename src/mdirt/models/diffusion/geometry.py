"""Object geometry from the shared room features."""

import math

import torch
import torch.nn.functional as F


def pool_instances(features, instances):
    """Average features over the footprint of each instance."""
    keys = []
    vectors = []
    for index, room in enumerate(instances):
        for instance in room.unique().tolist():
            if instance < 0:
                continue
            footprint = (room == instance).any(dim=-1)
            vectors.append(features[index][footprint].mean(dim=0))
            keys.append((index, instance))
    return keys, torch.stack(vectors) if vectors else None


def geometry_loss(model, features, batch):
    """Supervise yaw, height and bottom elevation on valid objects."""
    keys, vectors = pool_instances(features, batch["inst_map"])
    zero = features.new_zeros(())
    if not keys:
        return zero, zero, zero
    rooms, ids = zip(*keys)
    yaw = batch["orient_lut"][rooms, ids]
    height = batch["height_lut"][rooms, ids]
    offset = batch["offset_lut"][rooms, ids]
    valid_yaw = torch.isfinite(yaw) & (yaw != 0)
    valid_height = torch.isfinite(height) & (height != 0)
    valid_offset = valid_height & torch.isfinite(offset)

    orient_loss = height_loss = offset_loss = zero
    if valid_yaw.any():
        theta = yaw[valid_yaw]
        target = torch.stack((theta.cos(), theta.sin()), dim=-1)
        orient_loss = F.mse_loss(model.orient_head(vectors[valid_yaw]), target)
    if valid_height.any():
        pred = model.height_head(vectors[valid_height]).squeeze(-1)
        height_loss = F.mse_loss(pred, height[valid_height])
    if valid_offset.any():
        pred = model.offset_head(vectors[valid_offset]).squeeze(-1)
        offset_loss = F.mse_loss(pred, offset[valid_offset])
    return orient_loss, height_loss, offset_loss


def predict_geometry(model, features, instances):
    """Return geometry indexed by batch and instance."""
    keys, vectors = pool_instances(features, instances)
    if not keys:
        return {"orientations": {}, "heights": {}, "offsets": {}}
    direction = model.orient_head(vectors)
    yaw = torch.atan2(direction[:, 1], direction[:, 0]) % (2 * math.pi)
    return {
        "orientations": dict(zip(keys, yaw.tolist())),
        "heights": dict(zip(keys, model.height_head(vectors).flatten().tolist())),
        "offsets": dict(zip(keys, model.offset_head(vectors).flatten().tolist())),
    }
