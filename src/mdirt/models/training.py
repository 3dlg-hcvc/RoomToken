"""Train and validate the RoomTokens denoiser."""

import math
import random

import lightning as L
import torch

from mdirt.models.diffusion.model import MDiRT


def rotate_rooms(batch, seed, epoch, rank, batch_index):
    """Rotate each room and its yaw targets together."""
    rng = random.Random(f"{seed}:{epoch}:{rank}:{batch_index}")
    turns = [rng.randrange(4) for _ in batch["image_semantic"]]
    rotated = dict(batch)
    for key in ("image_semantic", "image_color", "image_part", "inst_map", "fixed_mask"):
        rotated[key] = torch.stack([torch.rot90(room, k, dims=(0, 1)) for room, k in zip(batch[key], turns)])
    yaw = batch["orient_lut"]
    delta = yaw.new_tensor(turns)[:, None] * (math.pi / 2)
    angles = (yaw - delta).remainder(2 * math.pi)
    # Zero marks padding, so store a full turn for zero yaw.
    angles = angles.masked_fill(angles == 0, 2 * math.pi)
    rotated["orient_lut"] = torch.where(batch["height_lut"] > 0, angles, yaw)
    return rotated


class MDiRTModule(L.LightningModule):
    def __init__(self, model_config, geometry, optim_config=None, augment=False, seed=0):
        super().__init__()
        self.save_hyperparameters()
        self.model = MDiRT(cfg=model_config)
        self.geometry = geometry
        self.nonfinite_steps = 0

    def forward(self, batch):
        return self.model(batch)

    def training_step(self, batch, batch_index):
        if self.hparams.augment:
            batch = rotate_rooms(batch, self.hparams.seed, self.current_epoch, self.global_rank, batch_index)
        loss = self(batch)["loss"]
        # Trainable heads can be inactive when a batch contains no furniture.
        coverage = sum(
            0.0 * parameter.float().sum() for parameter in self.parameters() if parameter.requires_grad
        )
        loss = loss + coverage
        if not torch.isfinite(loss):
            self.nonfinite_steps += 1
            if self.nonfinite_steps >= 10:
                raise FloatingPointError("Training produced ten non-finite losses")
            loss = coverage
        self.log("train/loss", loss, on_step=True, on_epoch=False, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_index):
        loss = self(batch)["loss"]
        self.log("val/loss", loss, on_step=False, on_epoch=True, sync_dist=True, prog_bar=True)
        return loss

    def on_save_checkpoint(self, checkpoint):
        checkpoint["nonfinite_steps"] = self.nonfinite_steps

    def on_load_checkpoint(self, checkpoint):
        self.nonfinite_steps = checkpoint.get("nonfinite_steps", 0)

    def configure_optimizers(self):
        options = self.hparams.optim_config
        self._initialize_layers()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=options["learning_rate"],
            betas=tuple(options["betas"]),
            weight_decay=options["weight_decay"],
        )
        total_steps = int(self.trainer.estimated_stepping_batches)
        warmup_steps = int(options["warmup_steps"])

        def learning_rate_scale(step):
            if step < warmup_steps:
                return max(1e-6, (step + 1) / warmup_steps)
            fraction = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
            return 0.5 * (1 + math.cos(math.pi * fraction))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_scale)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    @torch.no_grad()
    def _initialize_layers(self):
        """Exercise conditional paths before the optimizer collects parameters."""
        shape = (2, *self.model.data_shape)
        semantic = torch.randint(self.model.vocab_size, shape, device=self.device)
        self.model(
            {
                "image_semantic": semantic,
                "image_color": torch.randint(self.model.factor_color_vocab_size, shape, device=self.device),
                "image_part": torch.randint(self.model.factor_part_vocab_size, shape, device=self.device),
                "fixed_mask": torch.zeros_like(semantic, dtype=torch.bool),
                "label": torch.zeros(2, device=self.device, dtype=torch.long),
            }
        )
