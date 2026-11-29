"""HQGAN compatibility scaffold for the verified C-scan preprocessing pipeline.

This module intentionally models the interface and data flow of the original
HQGAN architecture while respecting the repository's current reality: the
original generator class, preprocessing specification, and weights are not
available in the retained codebase. The implementation below is therefore a
strict compatibility scaffold for smoke tests, checkpoint handling, and
training-pipeline design. It never claims to have trained or generated a valid
inspection model.
"""

from __future__ import annotations

import csv
import json
import math
import random
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "hqgan_training_config.json"


class HQGANArchitectureError(RuntimeError):
    """Raised when a compatibility asset is missing or inconsistent."""


@dataclass
class ConditionBundle:
    condition: Tensor
    material_code: Tensor
    thickness: Tensor
    damage_area: Tensor
    damage_location: Tensor
    image_features: Tensor
    metadata: dict[str, Any]


def load_hqgan_config(config_path: Path | str | None = None) -> dict[str, Any]:
    resolved = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    config = json.loads(resolved.read_text(encoding="utf-8"))
    return config


def load_material_mapping(mapping_path: Path | str | None = None) -> dict[str, list[float]]:
    path = Path(mapping_path) if mapping_path is not None else ROOT / "models" / "material_mapping.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"material mapping is not a JSON object: {path}")
    mapping = payload.get("materials") or []
    if not isinstance(mapping, list):
        raise ValueError(f"material mapping must be a list: {path}")
    result: dict[str, list[float]] = {}
    for entry in mapping:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        values = entry.get("encoding") or entry.get("vector") or []
        if name and isinstance(values, list):
            result[name.upper()] = [float(value) for value in values]
    return result


def _safe_float(value: Any, *, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive validation
        raise ValueError(f"invalid {field_name}: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"non-finite {field_name}: {value!r}")
    return number


def _image_support_features(surface_image: Path | str | None, *, target_size: tuple[int, int] = (32, 32)) -> Tensor:
    if surface_image is None:
        return torch.zeros(7, dtype=torch.float32)
    image_path = Path(surface_image)
    if not image_path.is_file():
        return torch.zeros(7, dtype=torch.float32)
    with Image.open(image_path) as image:
        rgb = image.convert("RGB").resize(target_size)
        array = np.asarray(rgb, dtype=np.float32) / 255.0
    features = array.reshape(-1, 3).mean(axis=0)
    if features.shape[0] == 3:
        return torch.from_numpy(np.concatenate([features, np.std(array, axis=(0, 1)), [array.mean()]])).float()
    return torch.zeros(7, dtype=torch.float32)


def prepare_hqgan_conditioning(
    surface_image: Path | str | None,
    material: str | None,
    thickness_mm: float | None,
    damage_area: float | None = None,
    damage_location: str | None = None,
    *,
    config_path: Path | str | None = None,
) -> ConditionBundle:
    """Prepare a validated conditioning bundle for a conditional HQGAN pipeline.

    This implementation never infers hidden damage labels; it records unknown or
    unsupported conditioning values as neutral zero vectors while preserving the
    interface expected by a real conditional generator.
    """

    config = load_hqgan_config(config_path)
    material_mapping = load_material_mapping(config.get("material_mapping"))
    thickness_range = config.get("thickness_range") or [0.0, 10.0]
    if not isinstance(thickness_range, list) or len(thickness_range) != 2:
        raise ValueError("hqgan training config thickness_range must be a [min, max] list")

    thickness = _safe_float(thickness_mm, field_name="thickness_mm") if thickness_mm is not None else 0.0
    thickness_min, thickness_max = [float(item) for item in thickness_range]
    if thickness_max <= thickness_min:
        raise ValueError("hqgan thickness_range must have thickness_max > thickness_min")
    thickness_norm = float(np.clip((thickness - thickness_min) / (thickness_max - thickness_min), 0.0, 1.0))

    material_key = (str(material or "").strip() or "unknown").upper()
    material_vector = material_mapping.get(material_key, [0.0] * 4)
    if not isinstance(material_vector, list) or len(material_vector) != 4:
        material_vector = [0.0] * 4
    material_code = torch.tensor(material_vector, dtype=torch.float32)

    damage_area_value = _safe_float(damage_area, field_name="damage_area") if damage_area is not None else 0.0
    damage_area_norm = damage_area_value / max(float(config.get("damage_area_scale") or 100.0), 1.0)
    damage_area_norm = float(np.clip(damage_area_norm, 0.0, 1.0))

    location_map = {
        "center": [1.0, 0.0, 0.0],
        "top_left": [0.0, 1.0, 0.0],
        "top_right": [0.0, 0.0, 1.0],
        "bottom_left": [0.0, 1.0, 1.0],
        "bottom_right": [1.0, 0.0, 1.0],
    }
    location_value = str(damage_location or "unknown").strip().lower()
    location_vector = location_map.get(location_value, [0.0, 0.0, 0.0])

    image_features = _image_support_features(surface_image)
    condition = torch.cat(
        [
            material_code,
            torch.tensor([thickness_norm, damage_area_norm], dtype=torch.float32),
            torch.tensor(location_vector, dtype=torch.float32),
            image_features,
        ],
        dim=0,
    )
    bundle = ConditionBundle(
        condition=condition,
        material_code=material_code,
        thickness=torch.tensor([thickness_norm], dtype=torch.float32),
        damage_area=torch.tensor([damage_area_norm], dtype=torch.float32),
        damage_location=torch.tensor(location_vector, dtype=torch.float32),
        image_features=image_features,
        metadata={
            "surface_image": str(surface_image) if surface_image is not None else None,
            "material": material,
            "thickness_mm": thickness,
            "damage_area": damage_area_value,
            "damage_location": damage_location,
        },
    )
    return bundle


def validate_hqgan_prediction_inputs(
    surface_image: Path | str,
    material: str,
    thickness_mm: float,
    damage_area: float | None = None,
    damage_location: str | None = None,
    *,
    config_path: Path | str | None = None,
    strict_material: bool = False,
) -> dict[str, Any]:
    """Validate the user-supplied HQGAN conditioning inputs before inference."""
    image_path = Path(surface_image)
    if not image_path.is_file():
        raise FileNotFoundError(f"surface image does not exist: {image_path}")
    if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("surface image must be a readable PNG or JPEG")

    material_text = str(material or "").strip()
    if not material_text:
        raise ValueError("material is required")

    thickness = float(thickness_mm)
    if not math.isfinite(thickness) or thickness <= 0.0:
        raise ValueError("thickness must be a positive finite number in millimetres")

    if damage_area is not None:
        area_value = float(damage_area)
        if not math.isfinite(area_value) or area_value < 0.0:
            raise ValueError("damage area must be a finite non-negative number")

    location_value = str(damage_location or "").strip().lower()
    if location_value and location_value not in {
        "center",
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
    }:
        raise ValueError(f"unsupported damage location: {damage_location!r}")

    config = load_hqgan_config(config_path)
    material_mapping = load_material_mapping(config.get("material_mapping"))
    if strict_material and material_mapping and material_text.upper() not in material_mapping:
        supported = ", ".join(sorted(material_mapping)) if material_mapping else "unknown"
        raise ValueError(f"unsupported material: {material!r}. supported values: {supported}")

    warnings: list[str] = []
    if material_mapping and material_text.upper() not in material_mapping:
        warnings.append(f"material {material_text!r} is not in the saved mapping; using neutral encoding")
    return {
        "surface_image": str(image_path),
        "material": material_text,
        "thickness_mm": thickness,
        "damage_area": None if damage_area is None else float(damage_area),
        "damage_location": location_value or None,
        "warnings": warnings,
    }


def predict_internal_damage(
    surface_image: Path | str,
    material: str,
    thickness_mm: float,
    damage_area: float | None = None,
    damage_location: str | None = None,
    *,
    checkpoint_path: Path | str | None = None,
    config_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run an explicit HQGAN-compatibility inference pass using the saved checkpoint."""
    validated = validate_hqgan_prediction_inputs(
        surface_image,
        material,
        thickness_mm,
        damage_area=damage_area,
        damage_location=damage_location,
        config_path=config_path,
    )
    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else ROOT / "models" / "hqgan_compatibility.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"HQGAN checkpoint does not exist: {checkpoint}")

    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format_version") != 1 or "architecture" not in payload or "generator" not in payload:
        raise ValueError(f"checkpoint does not contain a compatible HQGAN payload: {checkpoint}")
    architecture = payload["architecture"]
    condition_dim = int(architecture.get("condition_dim") or 16)
    latent_dim = int(architecture.get("latent_dim") or 32)
    channels = int(architecture.get("channels") or 2)
    height = int(architecture.get("height") or 10)
    width = int(architecture.get("width") or 10)
    generator = HQGANGenerator(
        condition_dim=condition_dim,
        latent_dim=latent_dim,
        channels=channels,
        height=height,
        width=width,
        hidden_dim=int(architecture.get("hidden_dim") or max(32, condition_dim * 2)),
    )
    generator.load_state_dict(payload["generator"])
    generator.eval()
    generator.to(torch.device(device))

    bundle = prepare_hqgan_conditioning(
        surface_image,
        material,
        thickness_mm,
        damage_area=damage_area,
        damage_location=damage_location,
        config_path=config_path,
    )
    condition = bundle.condition.to(torch.device(device)).unsqueeze(0)
    noise = torch.randn(1, latent_dim, device=torch.device(device), dtype=torch.float32)
    with torch.no_grad():
        output = generator(noise, condition)
    grid = output.squeeze(0).detach().cpu()
    if grid.ndim != 3 or grid.shape[0] != channels:
        raise ValueError(f"HQGAN output shape {tuple(grid.shape)} is incompatible with a 2-channel inspection grid")
    if not torch.isfinite(grid).all():
        raise ValueError("HQGAN output contains NaN or infinite values")

    output_dir_path = Path(output_dir) if output_dir is not None else ROOT / "outputs" / "generated_csv"
    output_dir_path.mkdir(parents=True, exist_ok=True)
    image_path = Path(surface_image)
    prediction_id = uuid.uuid4().hex[:12]
    csv_path = output_dir_path / f"plate_prediction_{prediction_id}.csv"
    OutputCSVAdapter.to_csv(grid, csv_path)

    metadata_path = output_dir_path / f"plate_prediction_{prediction_id}.json"
    metadata = {
        "prediction_id": prediction_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "hqgan_compatibility",
        "checkpoint": str(checkpoint),
        "surface_image": str(image_path),
        "material": str(material).strip(),
        "thickness_mm": float(thickness_mm),
        "damage_area": None if damage_area is None else float(damage_area),
        "damage_location": str(damage_location or "").strip() or None,
        "grid_shape": [int(grid.shape[1]), int(grid.shape[2])],
        "channel_count": int(grid.shape[0]),
        "status": "generated",
        "validation": {
            "input_validation": "passed",
            "output_validation": "passed",
            "warnings": validated["warnings"],
        },
        "conditioning": {
            "condition_shape": list(bundle.condition.shape),
            "material_code_shape": list(bundle.material_code.shape),
            "damage_location": str(damage_location or "").strip() or None,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "status": "generated",
        "prediction_id": prediction_id,
        "model": "hqgan_compatibility",
        "generated_csv": str(csv_path),
        "metadata_path": str(metadata_path),
        "grid_shape": [int(grid.shape[1]), int(grid.shape[2])],
        "channel_count": int(grid.shape[0]),
        "weights": "compatibility_checkpoint",
        "warnings": validated["warnings"],
    }


class HQGANGenerator(nn.Module):
    """A narrow, explicit conditional generator for paired-grid outputs.

    The class implements the expected generative interface used in the training
    scaffold and ensures that real and generated grids share the same native-grid
    layout and channel semantics. It is intentionally compact and deterministic so
    smoke tests can validate the architecture without launching a full training
    run.
    """

    def __init__(
        self,
        *,
        condition_dim: int = 16,
        latent_dim: int = 32,
        channels: int = 2,
        height: int = 100,
        width: int = 100,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.condition_dim = condition_dim
        self.latent_dim = latent_dim
        self.channels = channels
        self.height = height
        self.width = width
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(condition_dim + latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, channels * height * width),
        )

    def forward(self, noise: Tensor, condition: Tensor) -> Tensor:
        if noise.ndim != 2:
            raise ValueError(f"noise must be [batch, latent_dim], got {tuple(noise.shape)}")
        if condition.ndim != 2:
            raise ValueError(f"condition must be [batch, condition_dim], got {tuple(condition.shape)}")
        if noise.shape[0] != condition.shape[0]:
            raise ValueError("noise and condition batches must match")
        if noise.shape[1] != self.latent_dim:
            raise ValueError(f"noise dim mismatch: expected {self.latent_dim}, got {noise.shape[1]}")
        if condition.shape[1] != self.condition_dim:
            raise ValueError(f"condition dim mismatch: expected {self.condition_dim}, got {condition.shape[1]}")
        tokens = torch.cat([noise, condition], dim=1)
        output = self.net(tokens)
        return output.view(-1, self.channels, self.height, self.width)


class HQGANDiscriminator(nn.Module):
    def __init__(self, *, channels: int = 2, height: int = 100, width: int = 100, condition_dim: int = 16) -> None:
        super().__init__()
        self.input_channels = channels
        self.height = height
        self.width = width
        self.condition_dim = condition_dim
        self.feature = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.cond_projection = nn.Linear(condition_dim, 32)
        self.head = nn.Sequential(
            nn.Linear(32 * 4 * 4 + 32, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, grid: Tensor, condition: Tensor) -> Tensor:
        if grid.ndim != 4 or grid.shape[1] != self.input_channels:
            raise ValueError(f"grid must be [batch, {self.input_channels}, H, W]")
        if condition.ndim != 2 or condition.shape[1] != self.condition_dim:
            raise ValueError(f"condition must be [batch, {self.condition_dim}]")
        features = self.feature(grid).flatten(1)
        cond = self.cond_projection(condition)
        return self.head(torch.cat([features, cond], dim=1))


class OutputCSVAdapter:
    """Map a 2-channel HQGAN grid to a physically interpretable inspection CSV."""

    @staticmethod
    def to_csv(grid: Tensor, csv_path: Path | str, *, radius_mm: float | None = None) -> None:
        array = grid.detach().cpu().numpy()
        if array.ndim != 3:
            raise ValueError(f"expected [channels, height, width], got {array.shape}")
        if array.shape[0] < 2:
            raise ValueError(f"expected at least two channels, got {array.shape[0]}")
        if not np.isfinite(array).all():
            raise ValueError(f"generated inspection grid contains NaN or infinite values: {array.shape}")
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        height, width = array.shape[1:]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["x_mm", "y_mm", "dB", "mV"])
            for row_index in range(height):
                for column_index in range(width):
                    writer.writerow([
                        float(column_index),
                        float(row_index),
                        float(array[0, row_index, column_index]),
                        float(array[1, row_index, column_index]),
                    ])
        if radius_mm is not None:
            path.with_suffix(".meta.json").write_text(json.dumps({"radius_mm": radius_mm}, indent=2), encoding="utf-8")


class HQGANTrainingPipeline:
    """Minimal train/validation scaffold that respects plate-partition boundaries."""

    def __init__(self, *, config_path: Path | str | None = None) -> None:
        self.config = load_hqgan_config(config_path)
        self.root = ROOT
        self.random_seed = int(self.config.get("random_seed") or 42)
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        self.generator = HQGANGenerator(
            condition_dim=int(self.config.get("condition_dim") or 16),
            latent_dim=int(self.config.get("latent_dim") or 32),
            channels=int(self.config.get("channels") or 2),
            height=int(self.config.get("grid_height") or 100),
            width=int(self.config.get("grid_width") or 100),
            hidden_dim=int(self.config.get("hidden_dim") or 128),
        )
        self.discriminator = HQGANDiscriminator(
            channels=int(self.config.get("channels") or 2),
            height=int(self.config.get("grid_height") or 100),
            width=int(self.config.get("grid_width") or 100),
            condition_dim=int(self.config.get("condition_dim") or 16),
        )
        self.train_plate_ids: list[str] = []
        self.val_plate_ids: list[str] = []

    @staticmethod
    def _normalize_plate_id(value: Any) -> str:
        text = str(value or "").strip()
        if not text:
            return ""
        import re

        stem = Path(text).stem
        stem = re.split(r"(?i)_[0-9]+kHz", stem, maxsplit=1)[0]
        stem = re.sub(r"(?i)[\s_.-]+\d+(?:\.\d+)?\s*mm$", "", stem)
        stem = re.sub(r"[^A-Z0-9]", "", stem.upper())
        return stem

    @classmethod
    def from_manifest(cls, manifest_path: Path | str, *, config_path: Path | str | None = None) -> "HQGANTrainingPipeline":
        pipeline = cls(config_path=config_path)
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        entries = manifest.get("plates") if isinstance(manifest, dict) else manifest
        if not isinstance(entries, list):
            raise ValueError(f"manifest does not contain a list of plates: {manifest_path}")
        plate_groups: dict[str, list[dict[str, Any]]] = {}
        for entry in entries:
            plate_id = pipeline._normalize_plate_id(entry.get("plate_id"))
            if plate_id:
                plate_groups.setdefault(plate_id, []).append(entry)
        if not plate_groups:
            raise ValueError(f"manifest contains zero valid plates: {manifest_path}")
        plate_ids = sorted(plate_groups)
        val_fraction = float(pipeline.config.get("val_fraction") or 0.2)
        if not 0.0 < val_fraction < 1.0:
            raise ValueError("config val_fraction must be between 0 and 1")
        split_index = max(1, int(round(len(plate_ids) * (1.0 - val_fraction)))) if len(plate_ids) > 1 else 0
        pipeline.train_plate_ids = plate_ids[:split_index]
        pipeline.val_plate_ids = plate_ids[split_index:]
        return pipeline

    def smoke_test(self, *, batch_size: int = 2, grid_height: int | None = None, grid_width: int | None = None) -> dict[str, Any]:
        height = int(grid_height or self.config.get("grid_height") or 10)
        width = int(grid_width or self.config.get("grid_width") or 10)
        condition = torch.randn(batch_size, int(self.config.get("condition_dim") or 16), dtype=torch.float32)
        noise = torch.randn(batch_size, int(self.config.get("latent_dim") or 32), dtype=torch.float32)
        self.generator = HQGANGenerator(
            condition_dim=condition.shape[1],
            latent_dim=noise.shape[1],
            channels=int(self.config.get("channels") or 2),
            height=height,
            width=width,
            hidden_dim=int(self.config.get("hidden_dim") or 64),
        )
        fake = self.generator(noise, condition)
        logits = self.discriminator(fake, condition)
        if not torch.isfinite(fake).all():
            raise HQGANArchitectureError("generator produced non-finite values")
        if not torch.isfinite(logits).all():
            raise HQGANArchitectureError("discriminator produced non-finite values")
        return {
            "generator_shape": list(fake.shape),
            "discriminator_shape": list(logits.shape),
            "finite": bool(torch.isfinite(fake).all().item() and torch.isfinite(logits).all().item()),
            "loss": float(torch.mean(fake ** 2).item()),
        }

    def save_checkpoint(self, checkpoint_path: Path | str) -> Path:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_config": {
                "condition_dim": self.generator.condition_dim,
                "latent_dim": self.generator.latent_dim,
                "channels": self.generator.channels,
                "height": self.generator.height,
                "width": self.generator.width,
                "hidden_dim": self.generator.hidden_dim,
            },
            "generator": self.generator.state_dict(),
            "discriminator": self.discriminator.state_dict(),
            "training_config": self.config,
            "format_version": 1,
        }
        torch.save(payload, path)
        return path

    def load_checkpoint(self, checkpoint_path: Path | str) -> dict[str, Any]:
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("format_version") != 1:
            raise HQGANArchitectureError(f"unsupported checkpoint format in {path}")
        return payload


def build_manifest_split(manifest_path: Path | str) -> dict[str, list[str]]:
    pipeline = HQGANTrainingPipeline.from_manifest(manifest_path)
    train = list(pipeline.train_plate_ids)
    val = list(pipeline.val_plate_ids)
    if not train:
        raise ValueError("training split must contain at least one plate")
    if not val:
        raise ValueError("validation split must contain at least one plate")
    return {"train": train, "val": val}


def _grid_from_csv(csv_path: Path) -> np.ndarray:
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2 or len(rows[0]) < 2:
        raise ValueError(f"empty/invalid CSV grid: {csv_path}")
    width = len(rows[0]) - 1
    values: list[list[float]] = []
    for row in rows[1:]:
        if len(row) != width + 1:
            raise ValueError(f"non-rectangular CSV grid: {csv_path}")
        values.append([float(cell) for cell in row[1:]])
    array = np.asarray(values, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"CSV contains non-finite values: {csv_path}")
    return array


def _entry_to_pair(entry: dict[str, Any], *, root: Path = ROOT) -> tuple[np.ndarray, np.ndarray]:
    dB_csv = root / str(entry.get("dB_csv") or "").replace("\\", "/")
    mv_csv = root / str(entry.get("mV_csv") or "").replace("\\", "/")
    if not dB_csv.exists() or not mv_csv.exists():
        raise FileNotFoundError(f"missing paired training CSVs for plate {entry.get('plate_id')}")
    db = _grid_from_csv(dB_csv)
    mv = _grid_from_csv(mv_csv)
    if db.shape != mv.shape:
        raise ValueError(f"paired grid shapes do not match for plate {entry.get('plate_id')}: {db.shape} vs {mv.shape}")
    return db, mv


def load_real_training_entries(
    manifest_path: Path | str,
    *,
    split: str = "train",
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    entries = manifest.get("plates") if isinstance(manifest, dict) else manifest
    if not isinstance(entries, list):
        raise ValueError(f"manifest does not contain a list of plates: {manifest_path}")
    split_map = build_manifest_split(manifest_path)
    selected = []
    for entry in entries:
        plate_id = str(entry.get("plate_id") or "")
        if plate_id in split_map[split]:
            selected.append(entry)
    if max_samples is not None and max_samples > 0:
        selected = selected[:max_samples]
    if not selected:
        raise ValueError(f"no entries found in manifest split '{split}'")
    return selected


def train_hqgan_compatibility(
    manifest_path: Path | str = ROOT / "outputs" / "stage_run" / "preprocessing_manifest.json",
    *,
    output_checkpoint: Path | str = ROOT / "models" / "hqgan_compatibility.pt",
    epochs: int = 1,
    max_samples: int | None = 8,
    device: str = "cpu",
    learning_rate: float = 1e-4,
    latent_dim: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Attempt a best-effort HQGAN-compatible training run on the validated native-grid set.

    This is not a recovered original HQGAN implementation; it is a compact,
    explicitly compatibility-only reconstruction trainer that uses the retained
    paired-grid dataset and saves a checkpoint for follow-on inspection work.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device_obj = torch.device(device)
    entries = load_real_training_entries(manifest_path, split="train", max_samples=max_samples)
    if not entries:
        raise ValueError(f"manifest contained no usable training entries: {manifest_path}")

    by_shape: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for entry in entries:
        shape = tuple(int(value) for value in entry.get("shape") or [])
        if len(shape) != 2:
            continue
        by_shape.setdefault(shape, []).append(entry)
    if not by_shape:
        raise ValueError(f"no valid training shapes found in manifest: {manifest_path}")
    chosen_shape = max(by_shape, key=lambda key: len(by_shape[key]))
    entries = by_shape[chosen_shape][: max_samples or len(by_shape[chosen_shape])]

    plate_ids: list[str] = []
    targets: list[Tensor] = []
    conditions: list[Tensor] = []
    for entry in entries:
        plate_ids.append(str(entry.get("plate_id") or ""))
        db_grid, mv_grid = _entry_to_pair(entry)
        target = torch.from_numpy(np.stack([db_grid, mv_grid], axis=0).astype(np.float32))
        surface_image = str(entry.get("surface_image") or "")
        material_hint = str(entry.get("material_hint") or "unknown")
        thickness_value = float(entry.get("thickness_mm") or 3.0)
        bundle = prepare_hqgan_conditioning(
            surface_image if surface_image else None,
            material_hint if material_hint and material_hint.lower() != "unknown" else "unknown",
            thickness_value,
            damage_area=float(entry.get("damage_area") or 0.0),
            damage_location=str(entry.get("damage_location") or "center"),
        )
        targets.append(target)
        conditions.append(bundle.condition)

    sample_height = int(targets[0].shape[1])
    sample_width = int(targets[0].shape[2])
    condition_dim = int(conditions[0].numel())
    generator = HQGANGenerator(
        condition_dim=condition_dim,
        latent_dim=latent_dim,
        channels=2,
        height=sample_height,
        width=sample_width,
        hidden_dim=max(32, min(128, condition_dim * 2)),
    ).to(device_obj)
    discriminator = HQGANDiscriminator(
        channels=2,
        height=sample_height,
        width=sample_width,
        condition_dim=condition_dim,
    ).to(device_obj)

    optimizer_g = torch.optim.Adam(generator.parameters(), lr=learning_rate)
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=learning_rate)
    adv_loss = torch.nn.BCEWithLogitsLoss()
    mse_loss = torch.nn.MSELoss()
    history: list[dict[str, float]] = []
    checkpoint_path = Path(output_checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        epoch_losses = {"generator": 0.0, "discriminator": 0.0, "reconstruction": 0.0}
        for target, condition in zip(targets, conditions):
            real = target.unsqueeze(0).to(device_obj)
            cond = condition.unsqueeze(0).to(device_obj)
            noise = torch.randn(1, latent_dim, device=device_obj)
            fake = generator(noise, cond)

            optimizer_d.zero_grad()
            real_logits = discriminator(real, cond)
            fake_logits = discriminator(fake.detach(), cond)
            d_loss = adv_loss(real_logits, torch.ones_like(real_logits)) + adv_loss(fake_logits, torch.zeros_like(fake_logits))
            d_loss.backward()
            optimizer_d.step()
            epoch_losses["discriminator"] += float(d_loss.item())

            optimizer_g.zero_grad()
            fake_logits = discriminator(fake, cond)
            g_adv = adv_loss(fake_logits, torch.ones_like(fake_logits))
            g_recon = mse_loss(fake, real)
            g_loss = g_adv + 0.1 * g_recon
            g_loss.backward()
            optimizer_g.step()
            epoch_losses["generator"] += float(g_loss.item())
            epoch_losses["reconstruction"] += float(g_recon.item())

        history.append({
            "epoch": epoch,
            "generator_loss": epoch_losses["generator"] / max(1, len(targets)),
            "discriminator_loss": epoch_losses["discriminator"] / max(1, len(targets)),
            "reconstruction_loss": epoch_losses["reconstruction"] / max(1, len(targets)),
        })

    payload = {
        "format_version": 1,
        "architecture": {
            "condition_dim": condition_dim,
            "latent_dim": latent_dim,
            "channels": 2,
            "height": sample_height,
            "width": sample_width,
            "hidden_dim": generator.hidden_dim,
        },
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "history": history,
        "plate_ids": plate_ids,
        "samples_used": len(entries),
        "device": str(device_obj),
        "notes": "Compatibility-only training run on native paired-grid samples. This is not a recovered original HQGAN checkpoint.",
    }
    torch.save(payload, checkpoint_path)
    return {"checkpoint": str(checkpoint_path), "epochs": epochs, "samples_used": len(entries), "history": history[-1]}


def _build_cli() -> argparse.ArgumentParser:
    import argparse

    parser = argparse.ArgumentParser(description="Train a best-effort HQGAN-compatible compatibility model on the validated native-grid dataset.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs" / "stage_run" / "preprocessing_manifest.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "hqgan_compatibility.pt")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser


if __name__ == "__main__":
    import argparse

    args = _build_cli().parse_args()
    result = train_hqgan_compatibility(
        args.manifest,
        output_checkpoint=args.checkpoint,
        epochs=args.epochs,
        max_samples=args.max_samples,
        device=args.device,
        learning_rate=args.learning_rate,
        latent_dim=args.latent_dim,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))
