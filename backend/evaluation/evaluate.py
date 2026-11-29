"""Evaluate real held-out plate predictions and report only computed metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from backend.model.train import held_out_metrics


def csv_metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if prediction.shape != reference.shape:
        raise ValueError(
            f"prediction/reference shape mismatch: {prediction.shape} != {reference.shape}"
        )
    return held_out_metrics(prediction, reference)


def mean_csv_baseline(reference_shapes: Iterable[np.ndarray]) -> np.ndarray:
    targets = [np.asarray(target, dtype=np.float32) for target in reference_shapes]
    if not targets:
        raise ValueError("no training references supplied")
    shapes = {target.shape for target in targets}
    if len(shapes) != 1:
        raise ValueError("mean CSV baseline requires equal grid shapes")
    return np.mean(np.stack(targets, axis=0), axis=0)


def write_evaluation_report(
    output_path: Path,
    *,
    per_plate: list[dict[str, object]],
    aggregate: dict[str, object],
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "held_out_evaluation",
        "per_plate": per_plate,
        "aggregate": aggregate,
        "cscan_metrics": "not_computed_without_verified_ground_truth_cscan",
        "defect_localization": "not_computed_without_reliable_annotations",
        "limitation": "Surface images are not assumed to determine internal damage.",
    }
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return output_path
