"""Check 2D semantic slices and instance annotations after preprocessing."""

import argparse
from pathlib import Path

from data_processing.visualization import preview_processed_scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_path", type=Path, help="Processed RoomTokens HDF5 file")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--index", type=int, default=0, help="Zero-based room index in the split")
    parser.add_argument("--output", type=Path, default=Path("outputs/data_preview.png"))
    args = parser.parse_args()

    try:
        scene_id = preview_processed_scene(args.data_path, args.output, args.split, args.index)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved {scene_id} preview to {args.output}")


if __name__ == "__main__":
    main()
