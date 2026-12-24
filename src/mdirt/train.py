"""Configure the data loader, denoiser, and training callbacks."""

import hashlib
from pathlib import Path

import h5py
import lightning as L
import torch
from lightning.pytorch.loggers import WandbLogger

from data_processing.dataset import dataset_geometry, validate_heights
from mdirt.data_modules.multi_slice import RoomTokensDataModule
from mdirt.models.training import MDiRTModule
from mdirt.utils.checkpoints import EpochCheckpoints
from mdirt.utils.conditioning import load_conditions
from mdirt.utils.ema import EMACallback
from mdirt.utils.gallery import SampleGallery


def train(config):
    """Start a fresh run or resume the latest epoch in the output directory."""
    if not config["data"]["path"]:
        raise ValueError("Set data.path to a processed RoomTokens HDF5 file")
    path = Path(config["data"]["path"]).resolve()
    geometry = dataset_geometry(path)
    settings = dict(config["roomtokens"])
    settings["slice_heights_m"] = validate_heights(settings["slice_heights_m"])
    if settings != geometry:
        raise ValueError(f"Configured RoomTokens geometry does not match {path}")
    with h5py.File(path, "r") as dataset:
        if not len(dataset["train/indices"]) or not len(dataset["val/indices"]):
            raise ValueError("Training requires nonempty train and validation splits")
        validation_count = len(dataset["val/indices"])

    L.seed_everything(config["seed"], workers=True)
    torch.set_float32_matmul_precision("high")
    root = Path(config["output_dir"]).resolve()
    data = {key: value for key, value in config["data"].items() if key not in ("path", "augment")}
    model_config = dict(config["model"])
    size = geometry["grid_size"]
    model_config["data_shape"] = [size, size, len(geometry["slice_heights_m"])]
    colors = model_config["factor_num_colors"]
    datamodule = RoomTokensDataModule(path, geometry, colors, **data)

    module = MDiRTModule(model_config, geometry, config["optim"], config["data"]["augment"], config["seed"])
    ema = EMACallback(decay=config["ema"]["decay"])
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    identity = {
        "dataset_sha256": digest,
        "seed": config["seed"],
        "model": model_config,
        "geometry": geometry,
        "data": data,
        "optim": config["optim"],
        "trainer": config["trainer"],
        "ema": config["ema"],
        "augment": config["data"]["augment"],
    }
    checkpoints = EpochCheckpoints(root, identity)
    callbacks = [ema, checkpoints]
    log = config["logging"]
    if log["sample_every_steps"]:
        conditions = load_conditions(path, "val", 0, min(log["sample_count"], validation_count), geometry)
        callbacks.append(
            SampleGallery(
                conditions,
                root,
                log["sample_every_steps"],
                log["sample_steps"],
                log["temperature"],
                ema,
                checkpoints,
            )
        )
    logger = False
    if log["wandb_project"]:
        run_id = hashlib.sha256(str(root).encode()).hexdigest()[:12]
        logger = WandbLogger(
            project=log["wandb_project"],
            entity=log["wandb_entity"],
            name=root.name,
            id=run_id,
            resume="allow",
            save_dir=str(root),
            log_model=False,
        )
    root.mkdir(parents=True, exist_ok=True)
    trainer_options = config["trainer"]
    trainer = L.Trainer(
        **trainer_options,
        strategy="ddp_find_unused_parameters_false" if trainer_options["devices"] > 1 else "auto",
        callbacks=callbacks,
        logger=logger,
        default_root_dir=root,
        gradient_clip_val=config["optim"]["clip"],
        enable_checkpointing=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    last = root / "checkpoints" / "last.ckpt"
    trainer.fit(module, datamodule, ckpt_path=str(last) if last.is_file() else None)
