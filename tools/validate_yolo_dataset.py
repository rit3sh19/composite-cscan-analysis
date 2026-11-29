"""Validate a YOLO detection dataset without requiring the Ultralytics package."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image


def validate(root: Path) -> dict[str, int]:
    image_count = label_count = box_count = 0
    split_image_counts: dict[str, int] = {}
    errors: list[str] = []
    for split in ("train", "val"):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            errors.append(f"missing images/{split} or labels/{split}")
            continue
        split_image_counts[split] = 0
        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                continue
            image_count += 1
            split_image_counts[split] += 1
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                errors.append(f"missing label: {label_path}")
                continue
            label_count += 1
            with Image.open(image_path) as image:
                image.load()
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                fields = line.split()
                if len(fields) != 5:
                    errors.append(f"{label_path}:{line_number}: expected 5 fields")
                    continue
                try:
                    class_id, *coordinates = [float(value) for value in fields]
                except ValueError:
                    errors.append(f"{label_path}:{line_number}: non-numeric label")
                    continue
                if not all(math.isfinite(value) for value in (class_id, *coordinates)):
                    errors.append(f"{label_path}:{line_number}: values must be finite")
                elif class_id < 0 or class_id != int(class_id) or any(
                    value < 0 or value > 1 for value in coordinates
                ):
                    errors.append(f"{label_path}:{line_number}: values must be normalized to [0, 1]")
                elif (
                    coordinates[2] <= 0
                    or coordinates[3] <= 0
                    or coordinates[0] - coordinates[2] / 2 < 0
                    or coordinates[0] + coordinates[2] / 2 > 1
                    or coordinates[1] - coordinates[3] / 2 < 0
                    or coordinates[1] + coordinates[3] / 2 > 1
                ):
                    errors.append(
                        f"{label_path}:{line_number}: dent box must have positive size "
                        "and stay within image bounds"
                    )
                elif class_id != 0:
                    errors.append(
                        f"{label_path}:{line_number}: this one-class dent dataset "
                        "requires class id 0"
                    )
                else:
                    box_count += 1
    if errors:
        raise ValueError("\n".join(errors[:20]))
    if image_count == 0:
        raise ValueError("no YOLO images found")
    empty_splits = [split for split in ("train", "val") if split_image_counts.get(split, 0) == 0]
    if empty_splits:
        raise ValueError(
            f"each split must contain at least one image; empty splits: {', '.join(empty_splits)}"
        )
    return {"images": image_count, "labels": label_count, "boxes": box_count}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    try:
        print(validate(args.dataset))
    except ValueError as error:
        raise SystemExit(f"YOLO dataset validation failed:\n{error}") from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
