"""Cross-reference plate photos with the same plate's ultrasonic CSV pair."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .cscan import load_measurement_csv, write_heatmap
from .raw_reference import find_measurement_pair


def _robust_zscore(values: np.ndarray) -> np.ndarray:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = 1.4826 * mad
    if scale < 1e-8:
        scale = max(float(np.std(values)), 1e-6)
    return (values - median) / scale


def _select_scan_regions(
    scores: np.ndarray, max_candidates: int
) -> list[dict[str, Any]]:
    height, width = scores.shape
    window = max(4, round(min(height, width) * 0.1))
    step = max(1, window // 2)
    candidates: list[tuple[float, int, int, int, int]] = []
    margin_y = max(1, round(height * 0.04))
    margin_x = max(1, round(width * 0.04))
    for top in range(margin_y, max(margin_y + 1, height - margin_y - window + 1), step):
        bottom = min(height - margin_y, top + window)
        if bottom - top < window:
            continue
        for left in range(margin_x, max(margin_x + 1, width - margin_x - window + 1), step):
            right = min(width - margin_x, left + window)
            if right - left < window:
                continue
            score = float(np.mean(scores[top:bottom, left:right]))
            candidates.append((score, left, top, right, bottom))

    candidates.sort(reverse=True)
    selected: list[tuple[float, int, int, int, int]] = []
    for candidate in candidates:
        _, left, top, right, bottom = candidate
        overlaps = False
        for _, other_left, other_top, other_right, other_bottom in selected:
            intersection = max(0, min(right, other_right) - max(left, other_left)) * max(
                0, min(bottom, other_bottom) - max(top, other_top)
            )
            smaller_area = min(
                (right - left) * (bottom - top),
                (other_right - other_left) * (other_bottom - other_top),
            )
            if smaller_area and intersection / smaller_area > 0.35:
                overlaps = True
                break
        if not overlaps:
            selected.append(candidate)
        if len(selected) >= max_candidates:
            break

    return [
        {
            "rank": index,
            "relative_score": score,
            "grid_bbox_indices": [left, top, right, bottom],
        }
        for index, (score, left, top, right, bottom) in enumerate(selected, start=1)
    ]


def _mapped_box(
    region: dict[str, Any],
    scan_width: int,
    scan_height: int,
    image_width: int,
    image_height: int,
    flip_x: bool,
    flip_y: bool,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = region["grid_bbox_indices"]
    x1, x2 = left / scan_width, right / scan_width
    y1, y2 = top / scan_height, bottom / scan_height
    if flip_x:
        x1, x2 = 1.0 - x2, 1.0 - x1
    if flip_y:
        y1, y2 = 1.0 - y2, 1.0 - y1
    return (
        round(x1 * image_width),
        round(y1 * image_height),
        round(x2 * image_width),
        round(y2 * image_height),
    )


def _draw_overlay(
    source_image: Path,
    output_path: Path,
    regions: list[dict[str, Any]],
    scan_width: int,
    scan_height: int,
    *,
    flip_x: bool,
    flip_y: bool,
) -> None:
    with Image.open(source_image) as image_file:
        image = image_file.convert("RGB")
    draw = ImageDraw.Draw(image)
    for region in regions:
        box = _mapped_box(
            region,
            scan_width,
            scan_height,
            image.width,
            image.height,
            flip_x,
            flip_y,
        )
        draw.rectangle(box, outline=(255, 24, 24), width=max(3, image.width // 500))
        draw.text(
            (box[0] + 4, box[1] + 4),
            f"scan region {region['rank']}",
            fill=(255, 24, 24),
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def generate_scan_reference(
    surface_image: Path,
    output_dir: Path,
    *,
    data_root: Path,
    max_candidates: int = 4,
) -> dict[str, Any]:
    """Create same-plate CSV anomaly regions and orientation-hypothesis overlays."""
    if not surface_image.is_file():
        raise FileNotFoundError(f"surface image does not exist: {surface_image}")
    if max_candidates < 1:
        raise ValueError("max candidates must be positive")

    db_path, mv_path = find_measurement_pair(surface_image, data_root)
    db_grid = load_measurement_csv(db_path)
    mv_grid = load_measurement_csv(mv_path)
    db_values = np.asarray(db_grid.matrix, dtype=np.float64)
    mv_values = np.asarray(mv_grid.matrix, dtype=np.float64)
    if db_values.shape != mv_values.shape:
        raise ValueError(
            f"paired scan shapes differ: dB {db_values.shape}, mV {mv_values.shape}"
        )
    if db_grid.xs != mv_grid.xs or db_grid.ys != mv_grid.ys:
        raise ValueError("paired dB/mV scans have different coordinate axes")
    if db_values.ndim != 2 or min(db_values.shape) < 8:
        raise ValueError(f"paired scan grids are too small for region analysis: {db_values.shape}")
    if not np.isfinite(db_values).all() or not np.isfinite(mv_values).all():
        raise ValueError("paired scan grids contain NaN or infinite values")

    db_z = _robust_zscore(db_values)
    mv_z = _robust_zscore(mv_values)
    scores = np.sqrt((np.square(db_z) + np.square(mv_z)) / 2.0)
    regions = _select_scan_regions(scores, max_candidates)
    rows, columns = db_values.shape
    for region in regions:
        left, top, right, bottom = region["grid_bbox_indices"]
        region["scan_bbox_mm"] = [
            db_grid.xs[left],
            db_grid.ys[top],
            db_grid.xs[min(right - 1, columns - 1)],
            db_grid.ys[min(bottom - 1, rows - 1)],
        ]

    output_dir.mkdir(parents=True, exist_ok=True)
    db_heatmap = output_dir / "reference_dB_cscan.png"
    mv_heatmap = output_dir / "reference_mV_cscan.png"
    write_heatmap(db_grid, db_heatmap)
    write_heatmap(mv_grid, mv_heatmap)

    overlays: dict[str, str] = {}
    for name, flip_x, flip_y in (
        ("direct", False, False),
        ("flip_x", True, False),
        ("flip_y", False, True),
        ("flip_xy", True, True),
    ):
        overlay_path = output_dir / f"surface_scan_overlay_{name}.png"
        _draw_overlay(
            surface_image,
            overlay_path,
            regions,
            columns,
            rows,
            flip_x=flip_x,
            flip_y=flip_y,
        )
        overlays[name] = str(overlay_path)

    report: dict[str, Any] = {
        "status": "same_plate_scan_reference",
        "plate_id": surface_image.stem,
        "surface_image": str(surface_image),
        "source_dB_csv": str(db_path),
        "source_mV_csv": str(mv_path),
        "grid_shape": [rows, columns],
        "scan_x_mm": [db_grid.xs[0], db_grid.xs[-1]],
        "scan_y_mm": [db_grid.ys[0], db_grid.ys[-1]],
        "regions": regions,
        "cscan_dB_image": str(db_heatmap),
        "cscan_mV_image": str(mv_heatmap),
        "surface_overlays_by_orientation_hypothesis": overlays,
        "warning": (
            "Regions are selected from same-plate dB/mV scan outliers, not labels "
            "proving a dent. Overlays use proportional image mapping; scan-to-photo "
            "registration and axis orientation are not calibrated. Compare all four "
            "orientation hypotheses with the physical plate before interpreting."
        ),
        "report_path": str(output_dir / "scan_reference_report.json"),
    }
    (output_dir / "scan_reference_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
