"""Export sampled RoomTokens as SceneState JSON."""

import hydra

from mdirt.export import export_scenes


@hydra.main(version_base=None, config_path="../configs", config_name="export_scenestate")
def main(config):
    export_scenes(config)


if __name__ == "__main__":
    main()
