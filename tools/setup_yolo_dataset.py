"""Create the folder structure and one-class config for dent detection."""

from __future__ import annotations

import argparse
from pathlib import Path


DATA_YAML = """path: .
train: images/train
val: images/val
names:
  0: dent
"""


def initialize_dataset(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    config_path = root / "data.yaml"
    if config_path.exists():
        raise FileExistsError(f"refusing to overwrite existing dataset config: {config_path}")
    config_path.write_text(DATA_YAML, encoding="utf-8")
    return config_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("yolo_dataset"))
    args = parser.parse_args()
    config_path = initialize_dataset(args.dataset)
    print(f"created one-class dent dataset structure: {args.dataset.resolve()}")
    print(f"created dataset config: {config_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
