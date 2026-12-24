"""Generate RoomTokens conditioned on a saved floor plan."""

import hydra

from mdirt.inference import infer


@hydra.main(version_base=None, config_path="../configs", config_name="inference")
def main(config):
    infer(config)


if __name__ == "__main__":
    main()
