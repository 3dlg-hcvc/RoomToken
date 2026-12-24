"""Evaluate a directory of exported SceneState files."""

import argparse
import json
from pathlib import Path

from mdirt.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.directory), indent=2))


if __name__ == "__main__":
    main()
