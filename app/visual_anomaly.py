"""Heuristic screening for visually unusual regions in plate photographs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .dent_detection import discover_image_paths


def _candidate_windows(
    scores: np.ndarray,
    window_size: int,
    step: int,
    max_candidates: int,
    minimum_score: float,
    ignore_border_fraction: float = 0.05,
    ignore_bottom_fraction: float = 0.14,
) -> list[dict[str, Any]]:
    height, width = scores.shape
    min_x = round(width * ignore_border_fraction)
    max_x = width - min_x
    min_y = round(height * ignore_border_fraction)
    max_y = round(height * (1.0 - ignore_bottom_fraction))
    windows: list[tuple[float, int, int, int, int]] = []
    for top in range(0, height, step):
        bottom = min(height, top + window_size)
        if bottom - top < window_size // 2:
            continue
        if top < min_y or bottom > max_y:
            continue
        for left in range(0, width, step):
            right = min(width, left + window_size)
            if right - left < window_size // 2:
                continue
            if left < min_x or right > max_x:
                continue
            patch = scores[top:bottom, left:right]
            score = float(np.percentile(patch, 90))
            if score >= minimum_score:
                windows.append((score, left, top, right, bottom))

    windows.sort(reverse=True)
    selected: list[dict[str, Any]] = []
    for score, left, top, right, bottom in windows:
        overlaps = False
        for item in selected:
            x1, y1, x2, y2 = item["bbox_xyxy_px"]
            intersection = max(0, min(right, x2) - max(left, x1)) * max(
                0, min(bottom, y2) - max(top, y1)
            )
            smaller_area = min((right - left) * (bottom - top), (x2 - x1) * (y2 - y1))
            if smaller_area and intersection / smaller_area > 0.2:
                overlaps = True
                break
        if not overlaps:
            selected.append(
                {
                    "score": score,
                    "bbox_xyxy_px": [left, top, right, bottom],
                }
            )
        if len(selected) >= max_candidates:
            break
    return selected


def _multiscale_dog_scores(gray: Image.Image, window_size: int) -> np.ndarray:
    """Score compact image structures that persist across multiple scales."""
    responses: list[np.ndarray] = []
    base_scale = max(2, window_size // 32)
    for scale in sorted({base_scale, base_scale * 2, base_scale * 4, base_scale * 8}):
        fine = gray.filter(ImageFilter.GaussianBlur(scale))
        coarse = gray.filter(ImageFilter.GaussianBlur(scale * 2))
        difference = ImageChops.difference(fine, coarse).filter(
            ImageFilter.GaussianBlur(max(1, scale // 2))
        )
        values = np.asarray(difference, dtype=np.float32)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        robust_scale = max(1.4826 * mad, 1.0)
        responses.append(np.clip((values - median) / robust_scale, 0.0, 12.0))

    stacked = np.stack(responses)
    return np.mean(np.partition(stacked, -3, axis=0)[-3:], axis=0)


def screen_visual_anomalies(
    source: Path,
    output_dir: Path,
    window_size: int = 96,
    max_candidates: int = 8,
    minimum_score: float | None = None,
    method: str = "local_contrast",
) -> dict[str, Any]:
    """Highlight image anomalies using one of two untrained review heuristics.

    Neither method is a trained detector or can establish that a candidate is
    a dent. They only prioritize visually unusual regions for human inspection.
    """
    if window_size < 16:
        raise ValueError("window size must be at least 16 pixels")
    if max_candidates < 1:
        raise ValueError("maximum candidates must be positive")
    if method not in {"local_contrast", "multiscale_dog"}:
        raise ValueError("method must be 'local_contrast' or 'multiscale_dog'")
    if minimum_score is None:
        minimum_score = 8.0 if method == "local_contrast" else 2.0
    if not math.isfinite(minimum_score) or minimum_score < 0:
        raise ValueError("minimum score must be a finite, non-negative number")

    image_paths = discover_image_paths(source)
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for image_path in image_paths:
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
        gray = image.convert("L")
        if method == "multiscale_dog":
            scores = _multiscale_dog_scores(gray, window_size)
        else:
            background = gray.filter(
                ImageFilter.GaussianBlur(radius=max(4, window_size // 4))
            )
            gray_values = np.asarray(gray, dtype=np.float32)
            background_values = np.asarray(background, dtype=np.float32)
            detail = np.abs(gray_values - background_values)
            local_mean = np.asarray(
                gray.filter(
                    ImageFilter.GaussianBlur(radius=max(2, window_size // 10))
                ),
                dtype=np.float32,
            )
            scores = 0.65 * detail + 0.35 * np.abs(gray_values - local_mean)
        candidates = _candidate_windows(
            scores,
            window_size=window_size,
            step=max(8, window_size // 2),
            max_candidates=max_candidates,
            minimum_score=minimum_score,
        )

        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        for index, candidate in enumerate(candidates, start=1):
            left, top, right, bottom = candidate["bbox_xyxy_px"]
            draw.rectangle((left, top, right, bottom), outline=(255, 40, 30), width=4)
            draw.text((left + 3, top + 3), f"candidate {index}", fill=(255, 40, 30))
        relative_path = (
            image_path.relative_to(source)
            if source.is_dir()
            else Path(image_path.name)
        )
        annotated_path = output_dir / "images" / relative_path
        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        annotated.save(annotated_path)
        score_path = output_dir / "scores" / relative_path.with_suffix(".png")
        score_path.parent.mkdir(parents=True, exist_ok=True)
        maximum_score = max(float(scores.max()), 1.0)
        Image.fromarray(
            np.clip(scores / maximum_score * 255.0, 0, 255).astype(np.uint8)
        ).save(score_path)
        results.append(
            {
                "source": str(image_path),
                "annotated_image": str(annotated_path),
                "score_map": str(score_path),
                "image_width": image.width,
                "image_height": image.height,
                "candidate_count": len(candidates),
                "candidates": candidates,
            }
        )

    method_name = (
        "multiscale_dog_surface_texture_heuristic"
        if method == "multiscale_dog"
        else "local_contrast_visual_anomaly_heuristic"
    )
    report: dict[str, Any] = {
        "status": "screened",
        "method": method_name,
        "image_count": len(results),
        "candidate_count": sum(item["candidate_count"] for item in results),
        "minimum_score": minimum_score,
        "window_size_px": window_size,
        "score_maps": [item["score_map"] for item in results],
        "ignored_region": {
            "left_right_border_fraction": 0.05,
            "top_border_fraction": 0.05,
            "bottom_fraction": 0.14,
        },
        "images": results,
        "warning": (
            "These are unverified image-anomaly candidates, not dent detections. "
            "Texture, lighting, scratches, labels, and reflections may trigger them. "
            "Review the source and marked image; these heuristics do not replace "
            "calibrated 3D inspection or trained, validated detection."
        ),
        "report_path": str(output_dir / "visual_candidates.json"),
    }
    (output_dir / "visual_candidates.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
