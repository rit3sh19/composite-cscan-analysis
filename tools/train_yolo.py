"""Train a one-class dent detector once labeled surface photos are available."""

from __future__ import annotations

import argparse
from pathlib import Path

from validate_yolo_dataset import validate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--output", type=Path, default=Path("outputs/yolo"))
    parser.add_argument("--name", default="dent_detector")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    data_yaml = args.dataset / "data.yaml"
    if not data_yaml.is_file():
        raise SystemExit(
            f"missing dataset configuration: {data_yaml}. "
            "Run tools/setup_yolo_dataset.py first."
        )
    try:
        stats = validate(args.dataset)
    except ValueError as error:
        raise SystemExit(f"YOLO dataset validation failed:\n{error}") from error
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit(
            "Ultralytics is not installed. Install it in the selected environment "
            "before training; dataset validation succeeded: "
            f"{stats}"
        ) from error
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=str(args.output),
        name=args.name,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
