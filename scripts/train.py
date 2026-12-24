"""Train the architecture-conditioned RoomTokens denoiser."""

import hydra
from omegaconf import OmegaConf

from mdirt.train import train


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(config):
    train(OmegaConf.to_container(config, resolve=True))


if __name__ == "__main__":
    main()
