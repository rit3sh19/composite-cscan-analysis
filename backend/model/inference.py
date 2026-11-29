"""Offline inference entry point for a trained composite model."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from app.preprocessing.csv_processor import write_prediction_csv
from app.preprocessing.image_processor import preprocess_surface_image
from backend.cscan.cscan_generator import generate_cscan
from backend.model.composite_model import CompositeDamageModel


@dataclass(frozen=True)
class InferenceResult:
    csv_path: Path
    cscan_path: Path
    cscan_metadata: dict[str, object]
    db_values: np.ndarray
    mv_values: np.ndarray
    target_shape: tuple[int, int]
    parameter_mode: str


class CompositeInferenceEngine:
    """Load a checkpoint and run inference only; it never trains uploads."""

    def __init__(self, checkpoint_path: Path, device: torch.device | None = None) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise ValueError("checkpoint does not contain a CompositeDamageModel state dict")
        architecture = checkpoint.get("architecture")
        if not isinstance(architecture, dict):
            raise ValueError("checkpoint does not declare model architecture")
        parameter_mode = checkpoint.get("parameter_mode")
        if parameter_mode != "unknown":
            raise ValueError("inference currently requires a checkpoint trained with unknown metadata")
        self.parameter_mode = parameter_mode
        self.checkpoint_info = {
            "checkpoint": checkpoint_path.name,
            "fold": checkpoint.get("fold"),
            "epoch": checkpoint.get("epoch"),
            "seed": checkpoint.get("seed"),
            "architecture": dict(architecture),
        }
        self.grid = checkpoint.get("grid")
        if not isinstance(self.grid, dict):
            raise ValueError("checkpoint does not declare its physical output grid")
        try:
            height = int(self.grid["height"])
            width = int(self.grid["width"])
            x_min, x_max = float(self.grid["x_min_mm"]), float(self.grid["x_max_mm"])
            y_min, y_max = float(self.grid["y_min_mm"]), float(self.grid["y_max_mm"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("checkpoint output grid metadata is invalid") from error
        if (
            height < 1
            or width < 1
            or not np.isfinite([x_min, x_max, y_min, y_max]).all()
            or x_max < x_min
            or y_max < y_min
        ):
            raise ValueError("checkpoint output grid metadata is invalid")
        self.target_shape = (height, width)
        self.xs_mm = np.linspace(x_min, x_max, width, dtype=np.float32)
        self.ys_mm = np.linspace(y_min, y_max, height, dtype=np.float32)

        mean = torch.tensor(checkpoint.get("output_mean", [0.0, 0.0]), dtype=torch.float32)
        std = torch.tensor(checkpoint.get("output_std", [1.0, 1.0]), dtype=torch.float32)
        # Build the module shape; strict loading below restores its trained ResNet weights.
        self.model = CompositeDamageModel(
            d_model=int(architecture.get("d_model", 128)),
            layers=int(architecture.get("layers", 3)),
            heads=int(architecture.get("heads", 4)),
            dropout=float(architecture.get("dropout", 0.0)),
            pretrained_resnet=False,
            output_mean=mean,
            output_std=std,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

    def predict(
        self,
        surface_image: Path,
        *,
        parameters: Tensor,
        material_ids: Tensor,
        target_shape: tuple[int, int],
        output_csv: Path,
        output_cscan: Path | None = None,
        xs_mm: np.ndarray | None = None,
        ys_mm: np.ndarray | None = None,
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> InferenceResult:
        if target_shape != self.target_shape:
            raise ValueError(
                f"checkpoint requires target_shape {self.target_shape}, got {target_shape}"
            )
        _validate_unknown_parameter_inputs(parameters, material_ids)
        xs_mm = _validate_axis(xs_mm, self.xs_mm, "X")
        ys_mm = _validate_axis(ys_mm, self.ys_mm, "Y")

        if progress_callback is not None:
            progress_callback("image_preprocessing", "active")
        surface = preprocess_surface_image(surface_image, size=(224, 224))
        image = torch.from_numpy(surface).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        parameters = parameters.to(self.device)
        material_ids = material_ids.to(self.device)
        if progress_callback is not None:
            progress_callback("image_preprocessing", "complete")

        with torch.no_grad():
            result = self.model(
                image,
                parameters,
                material_ids,
                target_shape,
                progress_callback=progress_callback,
            )
        if progress_callback is not None:
            progress_callback("csv_generated", "active")
        physical = self.model.inverse_normalize(
            result["normalized_output"]
        ).cpu().numpy()[0]

        db_values = physical[0]
        mv_values = physical[1]
        csv_path = write_prediction_csv(
            output_csv,
            db_values,
            mv_values,
            xs_mm=xs_mm,
            ys_mm=ys_mm,
        )
        if progress_callback is not None:
            progress_callback("csv_generated", "complete")
        cscan_path = Path(output_cscan) if output_cscan is not None else csv_path.with_suffix(".png")
        if progress_callback is not None:
            progress_callback("cscan_generated", "active")
        cscan_metadata = generate_cscan(csv_path, cscan_path)
        if progress_callback is not None:
            progress_callback("cscan_generated", "complete")
        return InferenceResult(
            csv_path=csv_path,
            cscan_path=cscan_path,
            cscan_metadata=cscan_metadata,
            db_values=db_values,
            mv_values=mv_values,
            target_shape=target_shape,
            parameter_mode=self.parameter_mode,
        )


def _validate_axis(
    values: np.ndarray | None, expected: np.ndarray, name: str
) -> np.ndarray:
    if values is None:
        return expected
    axis = np.asarray(values, dtype=np.float32)
    if (
        axis.shape != expected.shape
        or not np.isfinite(axis).all()
        or not np.allclose(axis, expected, rtol=0.0, atol=1e-5)
    ):
        raise ValueError(f"{name} coordinates do not match the checkpoint physical grid")
    return axis


def _validate_unknown_parameter_inputs(parameters: Tensor, material_ids: Tensor) -> None:
    if (
        parameters.shape != (1, 4)
        or material_ids.shape != (1,)
        or material_ids.dtype != torch.long
    ):
        raise ValueError("unknown-parameter checkpoints require one zero-sentinel parameter row")
    if not torch.isfinite(parameters).all() or torch.count_nonzero(parameters).item() != 0:
        raise ValueError("checkpoint was trained with unknown parameters; pass the zero sentinel")
    if torch.count_nonzero(material_ids).item() != 0:
        raise ValueError("checkpoint was trained with unknown material; pass material ID 0")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--surface-image", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-cscan", type=Path)
    args = parser.parse_args(argv)

    engine = CompositeInferenceEngine(args.checkpoint)
    result = engine.predict(
        args.surface_image,
        parameters=torch.zeros((1, 4), dtype=torch.float32),
        material_ids=torch.zeros((1,), dtype=torch.long),
        target_shape=engine.target_shape,
        output_csv=args.output_csv,
        output_cscan=args.output_cscan,
    )
    print(
        json.dumps(
            {
                "csv": str(result.csv_path),
                "cscan": str(result.cscan_path),
                "grid": list(result.target_shape),
                "parameter_mode": result.parameter_mode,
                "cscan_metadata": result.cscan_metadata,
                "disclaimer": "Prediction is a model estimate, not a real inspection.",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
