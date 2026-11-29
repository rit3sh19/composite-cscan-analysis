"""Compatibility boundary for the retained HQGAN checkpoint.

This project does not contain the original HQGAN implementation or a verified
training setup. The adapter therefore accepts only compatibility checkpoints
produced by the native-grid scaffold in app.hqgan_pipeline and refuses to run
on arbitrary or invalid files.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .hqgan_pipeline import predict_internal_damage
from .validation import GenerationRequest


class HQGANUnavailableError(RuntimeError):
    """Raised when a compatible HQGAN architecture is not available."""


def generate_with_hqgan(
    *,
    checkpoint: Path,
    request: GenerationRequest | None = None,
    output_dir: Path | str | None = None,
    **_: object,
) -> dict[str, object]:
    """Generate inspection output using the saved compatibility HQGAN checkpoint."""
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_file():
        raise HQGANUnavailableError(f"HQGAN checkpoint does not exist: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as exc:  # pragma: no cover - guarded by explicit compatibility check
        raise HQGANUnavailableError(
            f"checkpoint is not a valid HQGAN payload: {checkpoint_path}"
        ) from exc
    if not isinstance(payload, dict) or payload.get("format_version") != 1 or "generator" not in payload:
        raise HQGANUnavailableError(
            f"checkpoint does not contain the compatibility HQGAN format required by this project: {checkpoint_path}"
        )
    if request is None:
        raise ValueError("a GenerationRequest is required to generate HQGAN inspection data")
    output_path = Path(output_dir) if output_dir is not None else Path("outputs") / "generated_csv"
    return predict_internal_damage(
        request.surface_image,
        request.material,
        request.thickness_mm,
        damage_area=request.damage_width_mm * request.damage_height_mm,
        damage_location=request.damage_location,
        checkpoint_path=checkpoint_path,
        output_dir=output_path,
    )
