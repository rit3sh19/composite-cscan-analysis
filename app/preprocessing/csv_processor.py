"""Strict parsing and validation for native ultrasonic measurement CSV files."""

from __future__ import annotations

import csv
import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class NativeMeasurementGrid:
    path: Path
    plate_id: str
    channel: str
    xs_mm: np.ndarray
    ys_mm: np.ndarray
    values: np.ndarray
    sha256: str


def normalize_plate_id(value: str | Path) -> str:
    stem = Path(value).stem
    stem = re.split(r"(?i)_[0-9]+kHz", stem, maxsplit=1)[0]
    stem = re.sub(r"(?i)[\s_.-]+\d+(?:\.\d+)?\s*mm$", "", stem)
    return re.sub(r"[^A-Z0-9]", "", stem.upper())


def parse_coordinate(value: str) -> float:
    text = str(value).strip().replace(",", "")
    match = re.match(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", text)
    if not match:
        raise ValueError(f"invalid coordinate header: {value!r}")
    coordinate = float(match.group(1))
    if not math.isfinite(coordinate):
        raise ValueError(f"non-finite coordinate header: {value!r}")
    return coordinate


def parse_native_csv(path: Path) -> NativeMeasurementGrid:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    name = path.name.lower()
    if ".db(" in name:
        channel = "dB"
    elif ".mv(" in name:
        channel = "mV"
    else:
        raise ValueError(f"{path}: filename does not identify a dB or mV channel")

    with path.open("r", newline="", encoding="utf-8-sig") as source:
        rows = list(csv.reader(source))
    if len(rows) < 2 or len(rows[0]) < 2:
        raise ValueError(f"{path}: measurement CSV is empty or lacks coordinate headers")

    xs = np.asarray([parse_coordinate(value) for value in rows[0][1:]], dtype=np.float32)
    ys = np.asarray([parse_coordinate(row[0]) for row in rows[1:]], dtype=np.float32)
    if any(len(row) != len(rows[0]) for row in rows[1:]):
        raise ValueError(f"{path}: inconsistent row widths")

    try:
        values = np.asarray(
            [[float(value) for value in row[1:]] for row in rows[1:]],
            dtype=np.float32,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: matrix contains non-numeric values") from error
    if values.size == 0:
        raise ValueError(f"{path}: measurement matrix is empty")
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: matrix contains NaN or infinite values")
    if values.shape != (len(ys), len(xs)):
        raise ValueError(f"{path}: matrix shape does not match coordinate headers")

    return NativeMeasurementGrid(
        path=path,
        plate_id=normalize_plate_id(path),
        channel=channel,
        xs_mm=xs,
        ys_mm=ys,
        values=values,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def validate_pair(db_grid: NativeMeasurementGrid, mv_grid: NativeMeasurementGrid) -> None:
    if db_grid.plate_id != mv_grid.plate_id:
        raise ValueError(
            f"dB/mV plate mismatch: {db_grid.plate_id!r} != {mv_grid.plate_id!r}"
        )
    if db_grid.channel != "dB" or mv_grid.channel != "mV":
        raise ValueError("pair must contain one dB grid and one mV grid")
    if db_grid.values.shape != mv_grid.values.shape:
        raise ValueError(
            f"dB/mV shape mismatch: {db_grid.values.shape} != {mv_grid.values.shape}"
        )
    if not np.array_equal(db_grid.xs_mm, mv_grid.xs_mm):
        raise ValueError("dB/mV X coordinate headers differ")
    if not np.array_equal(db_grid.ys_mm, mv_grid.ys_mm):
        raise ValueError("dB/mV Y coordinate headers differ")


def write_prediction_csv(
    path: Path,
    db_values: np.ndarray,
    mv_values: np.ndarray,
    *,
    xs_mm: np.ndarray | None = None,
    ys_mm: np.ndarray | None = None,
) -> Path:
    path = Path(path)
    db_values = np.asarray(db_values, dtype=np.float32)
    mv_values = np.asarray(mv_values, dtype=np.float32)
    if db_values.ndim != 2 or mv_values.shape != db_values.shape:
        raise ValueError("dB and mV values must be two-dimensional matrices with matching shapes")
    if not np.isfinite(db_values).all() or not np.isfinite(mv_values).all():
        raise ValueError("predicted dB/mV values must be finite")

    height, width = db_values.shape
    if xs_mm is None:
        xs_mm = np.arange(width, dtype=np.float32)
    if ys_mm is None:
        ys_mm = np.arange(height, dtype=np.float32)
    xs_mm = np.asarray(xs_mm, dtype=np.float32)
    ys_mm = np.asarray(ys_mm, dtype=np.float32)
    if xs_mm.shape != (width,) or ys_mm.shape != (height,):
        raise ValueError("coordinate arrays must match the predicted grid shape")
    if not np.isfinite(xs_mm).all() or not np.isfinite(ys_mm).all():
        raise ValueError("coordinate values must be finite")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("x_mm", "y_mm", "dB", "mV"))
        for y_index, y_mm in enumerate(ys_mm):
            for x_index, x_mm in enumerate(xs_mm):
                writer.writerow((
                    f"{float(x_mm):.9g}",
                    f"{float(y_mm):.9g}",
                    f"{float(db_values[y_index, x_index]):.9g}",
                    f"{float(mv_values[y_index, x_index]):.9g}",
                ))
    return path

