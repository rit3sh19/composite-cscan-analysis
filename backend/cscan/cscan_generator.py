"""Convert a prediction CSV into a 2D C-scan image."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def detect_columns(fieldnames: list[str]) -> tuple[str, str, str]:
    names = {name.strip().lower(): name for name in fieldnames}
    x_name = next((names[key] for key in ("x_mm", "x", "width_mm", "width") if key in names), None)
    y_name = next((names[key] for key in ("y_mm", "y", "length_mm", "length") if key in names), None)
    signal_name = next((names[key] for key in ("mv", "db", "signal") if key in names), None)
    if x_name is None or y_name is None or signal_name is None:
        raise ValueError("CSV must contain X, Y, and signal columns")
    return x_name, y_name, signal_name


def build_matrix(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    with csv_path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError("C-scan CSV has no header")
        x_name, y_name, signal_name = detect_columns(reader.fieldnames)
        rows = list(reader)
    if not rows:
        raise ValueError("C-scan CSV is empty")

    try:
        xs = sorted({float(row[x_name]) for row in rows})
        ys = sorted({float(row[y_name]) for row in rows})
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("C-scan CSV contains invalid X or Y coordinates") from error
    if not np.isfinite(xs).all() or not np.isfinite(ys).all():
        raise ValueError("C-scan CSV contains non-finite coordinates")

    x_index = {value: index for index, value in enumerate(xs)}
    y_index = {value: index for index, value in enumerate(ys)}
    matrix = np.full((len(ys), len(xs)), np.nan, dtype=np.float32)
    for row in rows:
        try:
            x = float(row[x_name])
            y = float(row[y_name])
            signal = float(row[signal_name])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("C-scan CSV contains invalid signal or coordinate values") from error
        if not np.isfinite(signal):
            raise ValueError("C-scan CSV contains a non-finite signal value")
        matrix[y_index[y], x_index[x]] = signal

    if np.isnan(matrix).any():
        ys_grid, xs_grid = np.mgrid[0:len(ys), 0:len(xs)]
        known = ~np.isnan(matrix)
        if not known.any():
            raise ValueError("C-scan matrix contains no values")
        try:
            import cv2
            interpolation = cv2.INPAINT_TELEA
            normalized = np.nan_to_num(matrix, nan=0.0)
            mask = known.astype(np.uint8)
            matrix = cv2.inpaint(normalized, 1 - mask, 3, interpolation)
            matrix = np.asarray(matrix, dtype=np.float32)
        except ImportError:
            for index in np.argwhere(np.isnan(matrix)):
                y, x = index
                distances = (xs_grid[known] - x) ** 2 + (ys_grid[known] - y) ** 2
                nearest = np.argmin(distances)
                matrix[y, x] = matrix[known][nearest]

    return matrix, np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), signal_name


def jet_colormap(normalized: np.ndarray) -> np.ndarray:
    normalized = np.clip(normalized, 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * normalized - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * normalized - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * normalized - 1.0), 0.0, 1.0)
    return np.stack([red, green, blue], axis=-1)


def generate_cscan(
    csv_path: Path,
    output_path: Path,
) -> dict[str, object]:
    matrix, xs, ys, channel = build_matrix(csv_path)
    low = float(matrix.min())
    high = float(matrix.max())
    if high > low:
        normalized = (matrix - low) / (high - low)
    else:
        normalized = np.zeros_like(matrix)
    rgb = np.rint(jet_colormap(normalized) * 255.0).astype(np.uint8)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(output_path)

    metadata_path = output_path.with_suffix(".json")
    metadata = {
        "source_csv": str(Path(csv_path).as_posix()),
        "output_png": str(output_path.as_posix()),
        "channel": channel,
        "width": int(len(xs)),
        "height": int(len(ys)),
        "x_min_mm": float(xs.min()),
        "x_max_mm": float(xs.max()),
        "y_min_mm": float(ys.min()),
        "y_max_mm": float(ys.max()),
        "value_min": low,
        "value_max": high,
        "colormap": "jet",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
