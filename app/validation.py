"""Validation for user-supplied plate generation conditions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GenerationRequest:
    surface_image: Path
    material: str
    thickness_mm: float
    damage_width_mm: float
    damage_height_mm: float
    damage_location: str
    seed: int = 42


def validate_image(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"surface image does not exist: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"surface image is empty: {path}")
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("surface image must be .jpg, .jpeg, or .png")


def validate_request(request: GenerationRequest) -> None:
    validate_image(request.surface_image)
    if not request.material.strip():
        raise ValueError("material is required")
    if request.thickness_mm <= 0:
        raise ValueError("thickness must be positive")
    if request.damage_width_mm <= 0 or request.damage_height_mm <= 0:
        raise ValueError("damage width and height must be positive")
    if request.damage_location not in {
        "center",
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
    }:
        raise ValueError("unsupported damage location")
