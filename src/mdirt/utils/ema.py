"""Maintain exponential moving averages of trainable parameters."""

import torch
from lightning.pytorch.callbacks import Callback


class EMACallback(Callback):
    """Use averaged parameters for validation and sampling."""

    def __init__(self, decay):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.last_step = -1

    def on_train_start(self, trainer, pl_module):
        for name, param in pl_module.named_parameters():
            if not param.requires_grad:
                continue
            if name in self.shadow:
                self.shadow[name] = self.shadow[name].to(param)
            else:
                self.shadow[name] = param.detach().clone()

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == 0 or step == self.last_step:
            return
        params = dict(pl_module.named_parameters())
        torch._foreach_lerp_(
            list(self.shadow.values()), [params[name] for name in self.shadow], 1.0 - self.decay
        )
        self.last_step = step

    @torch.no_grad()
    def apply_ema(self, module):
        if self.backup:
            return
        for name, param in module.named_parameters():
            if name in self.shadow:
                self.backup[name] = param.detach().clone()
                param.copy_(self.shadow[name])

    @torch.no_grad()
    def restore_training_weights(self, module):
        for name, param in module.named_parameters():
            if name in self.backup:
                param.copy_(self.backup[name])
        self.backup.clear()

    def on_validation_start(self, trainer, pl_module):
        self.apply_ema(pl_module)

    def on_validation_end(self, trainer, pl_module):
        self.restore_training_weights(pl_module)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["ema_shadow"] = {name: value.cpu() for name, value in self.shadow.items()}
        checkpoint["ema_last_updated_step"] = self.last_step

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        self.shadow = checkpoint["ema_shadow"]
        self.last_step = checkpoint["ema_last_updated_step"]
