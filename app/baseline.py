"""Explicit development baseline for CSV and C-scan pipeline validation."""

from __future__ import annotations

import csv
import math
from pathlib import Path

from .validation import GenerationRequest


GRID_WIDTH = 55
GRID_HEIGHT = 100
GRID_WIDTH_MM = 55.0
GRID_HEIGHT_MM = 100.0


def location_center(location: str) -> tuple[float, float]:
    return {
        "center": (0.5, 0.5),
        "top_left": (0.2, 0.2),
        "top_right": (0.8, 0.2),
        "bottom_left": (0.2, 0.8),
        "bottom_right": (0.8, 0.8),
    }[location]


def generate_baseline_csv(request: GenerationRequest, output: Path) -> dict[str, object]:
    center_x, center_y = location_center(request.damage_location)
    center_x *= GRID_WIDTH_MM
    center_y *= GRID_HEIGHT_MM
    sigma_x = max(request.damage_width_mm / 2.0, 0.5)
    sigma_y = max(request.damage_height_mm / 2.0, 0.5)
    rows: list[dict[str, object]] = []
    for y_index in range(GRID_HEIGHT):
        y = float(y_index)
        for x_index in range(GRID_WIDTH):
            x = float(x_index)
            distance = ((x - center_x) / sigma_x) ** 2 + (
                (y - center_y) / sigma_y
            ) ** 2
            damage_response = math.exp(-0.5 * distance)
            signal = damage_response * (1.0 + request.thickness_mm / 10.0)
            rows.append({"x_mm": x, "y_mm": y, "signal": signal})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=("x_mm", "y_mm", "signal"))
        writer.writeheader()
        writer.writerows(rows)
    return {
        "model": "deterministic_damage_condition_baseline",
        "status": "development_only",
        "rows": len(rows),
        "grid_width": GRID_WIDTH,
        "grid_height": GRID_HEIGHT,
    }
