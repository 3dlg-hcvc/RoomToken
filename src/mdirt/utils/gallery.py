"""Log generated layouts for fixed validation rooms."""

import torch
from lightning.pytorch.callbacks import Callback

from data_processing.visualization import render_roomtokens
from mdirt.utils.checkpoints import capture_rng, restore_rng
from mdirt.utils.conditioning import stack_conditions


class SampleGallery(Callback):
    def __init__(self, conditions, root, every_steps, sample_steps, temperature, ema, coordinator):
        self.conditions = conditions
        self.root = root
        self.every_steps = every_steps
        self.sample_steps = sample_steps
        self.temperature = temperature
        self.ema = ema
        self.coordinator = coordinator
        self.last_step = -1

    def on_train_start(self, trainer, module):
        self.last_step = trainer.global_step

    @torch.inference_mode()
    def on_train_batch_end(self, trainer, module, outputs, batch, batch_index):
        step = trainer.global_step
        if step <= 0 or step % self.every_steps or step == self.last_step:
            return
        self.last_step = step
        error = None
        if trainer.is_global_zero:
            state = capture_rng(module.device)
            training = module.training
            try:
                self.ema.apply_ema(module)
                module.eval()
                images = []
                for index, condition in enumerate(self.conditions):
                    architecture, mask, labels = stack_conditions([condition], module.device)
                    generator = torch.Generator(device=module.device).manual_seed(42 + index)
                    sample = module.model.sample(
                        1,
                        module.device,
                        cond=labels,
                        num_steps=self.sample_steps,
                        temperature=self.temperature,
                        generator=generator,
                        boundary_tokens=architecture,
                        boundary_mask=mask,
                        show_progress=False,
                    )
                    fields = [
                        sample[key][0].cpu().permute(2, 0, 1).numpy() for key in ("semantic", "color", "part")
                    ]
                    path = self.root / "samples" / f"step-{step:08d}-{index}.png"
                    render_roomtokens(
                        *fields,
                        module.geometry["slice_heights_m"],
                        module.model.factor_num_colors,
                        path,
                        condition["scene_id"],
                    )
                    images.append(str(path))
                if trainer.logger is not None:
                    trainer.logger.log_image(key="samples/multislice", images=images, step=step)
            except Exception as exc:  # noqa: BLE001 - Relay failures to every rank.
                error = str(exc)
            finally:
                self.ema.restore_training_weights(module)
                module.train(training)
                restore_rng(state, module.device)
        error = self.coordinator.broadcast(trainer, error)
        if error:
            raise RuntimeError(f"Sample gallery failed: {error}")
