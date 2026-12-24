"""Rasterize the rooms in a split manifest."""

import hydra

from data_processing.preprocess import preprocess


@hydra.main(version_base=None, config_path="../configs", config_name="preprocess")
def main(config):
    preprocess(config.manifest, config.output, config.roomtokens)
    print(f"Saved RoomTokens to {config.output}")


if __name__ == "__main__":
    main()
