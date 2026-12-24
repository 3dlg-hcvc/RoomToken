"""Save the latest epoch and the best validation checkpoint."""

import math
import random
import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from lightning.fabric.utilities.data import _set_sampler_epoch
from lightning.pytorch.callbacks import Callback


def capture_rng(device):
    numpy = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy[0], numpy[1].tolist(), *numpy[2:]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy[0], np.asarray(numpy[1], dtype=np.uint32), *numpy[2:]))
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


class EpochCheckpoints(Callback):
    def __init__(self, output_dir, identity):
        self.root = Path(output_dir)
        self.identity = identity
        self.best_loss = math.inf
        self.rng = None
        self.control_group = None

    def setup(self, trainer, module, stage):
        if trainer.world_size > 1:
            self.control_group = dist.new_group(backend="gloo", timeout=timedelta(minutes=30))

    def broadcast(self, trainer, value):
        if trainer.world_size == 1:
            return value
        values = [value if trainer.is_global_zero else None]
        dist.broadcast_object_list(values, src=0, group=self.control_group)
        return values[0]

    def state_dict(self):
        return {"identity": self.identity, "best_loss": self.best_loss, "rng": self.rng}

    def load_state_dict(self, state):
        if self.identity != state["identity"]:
            raise ValueError("Dataset or training configuration changed across resume")
        self.best_loss = state["best_loss"]
        self.rng = state["rng"]

    def on_train_start(self, trainer, module):
        if self.rng is None:
            return
        if len(self.rng) != trainer.world_size:
            raise ValueError("Resume requires the original number of training processes")
        loop = trainer.fit_loop
        # Restore prefetched batches on resume.
        for loader in loop._combined_loader.flattened:
            _set_sampler_epoch(loader, trainer.current_epoch)
        restore_rng(self.rng[trainer.global_rank], module.device)
        iter(loop._data_fetcher)

    def on_train_epoch_end(self, trainer, module):
        score = float(trainer.callback_metrics["val/loss"])
        if not math.isfinite(score):
            raise FloatingPointError("Non-finite validation loss")
        improved = score < self.best_loss
        if improved:
            self.best_loss = score
        state = capture_rng(module.device)
        self.rng = [state]
        if trainer.world_size > 1:
            self.rng = [None] * trainer.world_size
            dist.all_gather_object(self.rng, state, group=self.control_group)

        directory = self.root / "checkpoints"
        if trainer.is_global_zero:
            directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / ".last.ckpt.tmp"
        trainer.save_checkpoint(temporary)
        error = None
        if trainer.is_global_zero:
            try:
                if improved:
                    best = directory / ".best.ckpt.tmp"
                    shutil.copyfile(temporary, best)
                    best.replace(directory / "best.ckpt")
                temporary.replace(directory / "last.ckpt")
            except OSError as exc:
                error = str(exc)
        error = self.broadcast(trainer, error)
        if error:
            raise OSError(error)
