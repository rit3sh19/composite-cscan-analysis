"""Plate-level cross-validation for the composite damage model."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from PIL import Image
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.cscan import _jet, generate_cscan
from app.preprocessing.csv_processor import (
    NativeMeasurementGrid,
    parse_native_csv,
    validate_pair,
    write_prediction_csv,
)
from app.preprocessing.image_processor import preprocess_surface_image
from backend.model.composite_model import CompositeDamageModel


@dataclass(frozen=True)
class PlateSample:
    plate_id: str
    image_path: Path
    dB_reference_image: Path
    mV_reference_image: Path
    target: np.ndarray
    native_target: np.ndarray
    native_xs: np.ndarray
    native_ys: np.ndarray
    crop_x_indices: np.ndarray
    crop_y_indices: np.ndarray


def _resolve(root: Path, relative_path: str) -> Path:
    path = Path(relative_path)
    return path if path.is_absolute() else root / path


def load_reviewed_plates(
    mapping_path: Path,
) -> tuple[list[PlateSample], np.ndarray, np.ndarray]:
    mapping_path = Path(mapping_path).resolve()
    payload = json.loads(mapping_path.read_text(encoding="utf-8"))
    entries = payload.get("accepted")
    if not isinstance(entries, list) or not entries:
        raise ValueError("reviewed mapping must contain a non-empty accepted list")
    root = mapping_path.parents[2]

    parsed: list[dict[str, Any]] = []
    for entry in entries:
        plate_id = str(entry["plate_id"])
        if not str(entry.get("mapping_status", "")).startswith("high_confidence_file_evidence"):
            raise ValueError(f"{plate_id}: mapping is not marked as reviewed evidence")
        image_path = _resolve(root, str(entry["surface_image"]))
        ply_path = _resolve(root, str(entry["ply_file"]))
        db_path = _resolve(root, str(entry["dB_csv"]))
        mv_path = _resolve(root, str(entry["mV_csv"]))
        db_reference = _resolve(root, str(entry["cscan_dB_reference"]))
        mv_reference = _resolve(root, str(entry["cscan_mV_reference"]))
        for path in (image_path, ply_path, db_reference, mv_reference):
            if not path.is_file():
                raise FileNotFoundError(f"{plate_id}: mapped asset does not exist: {path}")

        db_grid = parse_native_csv(db_path)
        mv_grid = parse_native_csv(mv_path)
        validate_pair(db_grid, mv_grid)
        if db_grid.plate_id != plate_id:
            raise ValueError(
                f"{plate_id}: CSV plate ID {db_grid.plate_id!r} does not match mapping"
            )
        parsed.append(
            {
                "plate_id": plate_id,
                "image_path": image_path,
                "db_reference": db_reference,
                "mv_reference": mv_reference,
                "db_grid": db_grid,
                "mv_grid": mv_grid,
            }
        )

    ids = [row["plate_id"] for row in parsed]
    if len(ids) != len(set(ids)):
        raise ValueError("reviewed mapping contains duplicate physical plate IDs")

    common_x = set(float(value) for value in parsed[0]["db_grid"].xs_mm)
    common_y = set(float(value) for value in parsed[0]["db_grid"].ys_mm)
    for row in parsed[1:]:
        common_x.intersection_update(float(value) for value in row["db_grid"].xs_mm)
        common_y.intersection_update(float(value) for value in row["db_grid"].ys_mm)
    xs = np.asarray(sorted(common_x), dtype=np.float32)
    ys = np.asarray(sorted(common_y), dtype=np.float32)
    if xs.size < 2 or ys.size < 2:
        raise ValueError("mapped plates have no useful shared physical coordinate region")
    if not np.allclose(np.diff(xs), np.diff(xs)[0]) or not np.allclose(
        np.diff(ys), np.diff(ys)[0]
    ):
        raise ValueError("shared X/Y coordinates are not uniformly spaced")

    samples: list[PlateSample] = []
    for row in parsed:
        db_grid: NativeMeasurementGrid = row["db_grid"]
        mv_grid: NativeMeasurementGrid = row["mv_grid"]
        x_indices = np.asarray(
            [int(np.flatnonzero(db_grid.xs_mm == value)[0]) for value in xs],
            dtype=np.int64,
        )
        y_indices = np.asarray(
            [int(np.flatnonzero(db_grid.ys_mm == value)[0]) for value in ys],
            dtype=np.int64,
        )
        native = np.stack((db_grid.values, mv_grid.values), axis=0).astype(np.float32)
        cropped = native[:, y_indices][:, :, x_indices]
        samples.append(
            PlateSample(
                plate_id=row["plate_id"],
                image_path=row["image_path"],
                dB_reference_image=row["db_reference"],
                mV_reference_image=row["mv_reference"],
                target=cropped,
                native_target=native,
                native_xs=db_grid.xs_mm.copy(),
                native_ys=db_grid.ys_mm.copy(),
                crop_x_indices=x_indices,
                crop_y_indices=y_indices,
            )
        )
    return samples, xs, ys


def leave_one_plate_out_splits(
    plate_ids: Iterable[str],
) -> list[tuple[list[str], list[str]]]:
    ids = sorted(set(plate_ids))
    if len(ids) < 2:
        raise ValueError("at least two physical plates are required")
    return [([plate for plate in ids if plate != held_out], [held_out]) for held_out in ids]


def k_fold_plate_splits(
    plate_ids: Iterable[str], *, folds: int = 5, seed: int = 42
) -> list[tuple[list[str], list[str]]]:
    ids = sorted(set(plate_ids))
    if folds < 2 or folds > len(ids):
        raise ValueError("fold count must be between 2 and the number of unique plates")
    random.Random(seed).shuffle(ids)
    groups = np.array_split(np.asarray(ids, dtype=object), folds)
    splits = []
    for group in groups:
        test_ids = sorted(str(value) for value in group.tolist())
        train_ids = sorted(set(ids).difference(test_ids))
        if set(train_ids).intersection(test_ids):
            raise RuntimeError("plate-level split contains leakage")
        splits.append((train_ids, test_ids))
    return splits


def spatial_correlation(prediction: np.ndarray, reference: np.ndarray) -> float:
    pred = np.asarray(prediction, dtype=np.float64).reshape(-1)
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    if pred.size < 2 or np.std(pred) == 0 or np.std(ref) == 0:
        return float("nan")
    return float(np.corrcoef(pred, ref)[0, 1])


def held_out_metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if prediction.shape != reference.shape:
        raise ValueError("prediction and reference shapes must match")
    difference = prediction - reference
    mse = float(np.mean(np.square(difference)))
    return {
        "mae": float(np.mean(np.abs(difference))),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "spatial_correlation": spatial_correlation(prediction, reference),
    }


def mean_training_baseline(train_targets: list[np.ndarray]) -> np.ndarray:
    if not train_targets:
        raise ValueError("training set is empty")
    shapes = {np.asarray(target).shape for target in train_targets}
    if len(shapes) != 1:
        raise ValueError("mean baseline requires common-grid training targets")
    return np.mean(np.stack(train_targets, axis=0), axis=0)


def set_fixed_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def _image_tensor(path: Path) -> Tensor:
    array = preprocess_surface_image(path, size=(224, 224))
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _augment_image(image: Tensor) -> Tensor:
    mean = image.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = image.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    rgb = image * std + mean
    contrast = float(torch.empty(1).uniform_(0.95, 1.05).item())
    brightness = float(torch.empty(1).uniform_(-0.04, 0.04).item())
    noise = torch.randn_like(rgb) * 0.01
    rgb = ((rgb - 0.5) * contrast + 0.5 + brightness + noise).clamp(0.0, 1.0)
    return (rgb - mean) / std


def _unknown_parameter_inputs(device: torch.device) -> tuple[Tensor, Tensor]:
    numeric = torch.zeros((1, 4), dtype=torch.float32, device=device)
    material_id = torch.zeros((1,), dtype=torch.long, device=device)
    return numeric, material_id


def _make_model(
    *,
    device: torch.device,
    mean: np.ndarray,
    std: np.ndarray,
    d_model: int,
    layers: int,
    heads: int,
    dropout: float,
) -> CompositeDamageModel:
    model = CompositeDamageModel(
        d_model=d_model,
        layers=layers,
        heads=heads,
        dropout=dropout,
        pretrained_resnet=True,
        output_mean=torch.as_tensor(mean, dtype=torch.float32),
        output_std=torch.as_tensor(std, dtype=torch.float32),
    ).to(device)
    tokenizer = model.patch_tokenizer
    for module in (tokenizer.stem, tokenizer.layer1, tokenizer.layer2):
        for parameter in module.parameters():
            parameter.requires_grad = False
    return model


def _freeze_early_resnet_batch_norm(model: CompositeDamageModel) -> None:
    tokenizer = model.patch_tokenizer
    tokenizer.stem.eval()
    tokenizer.layer1.eval()
    tokenizer.layer2.eval()


def _optimizer_for(model: CompositeDamageModel, learning_rate: float) -> torch.optim.Optimizer:
    tokenizer = model.patch_tokenizer
    pretrained = [
        parameter
        for module in (tokenizer.layer3, tokenizer.layer4)
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    pretrained_ids = {id(parameter) for parameter in pretrained}
    main = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in pretrained_ids
    ]
    groups: list[dict[str, Any]] = [{"params": main, "lr": learning_rate}]
    if pretrained:
        groups.append({"params": pretrained, "lr": learning_rate * 0.05})
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def _normalized_target(sample: PlateSample, mean: np.ndarray, std: np.ndarray) -> Tensor:
    normalized = (sample.target - mean[:, None, None]) / std[:, None, None]
    return torch.from_numpy(normalized.astype(np.float32))


def _predict_physical(
    model: CompositeDamageModel,
    sample: PlateSample,
    device: torch.device,
) -> np.ndarray:
    image = _image_tensor(sample.image_path).unsqueeze(0).to(device)
    parameters, material_ids = _unknown_parameter_inputs(device)
    with torch.no_grad():
        result = model(
            image,
            parameters,
            material_ids,
            tuple(sample.target.shape[-2:]),
        )
        physical = model.inverse_normalize(result["normalized_output"])
    return physical.detach().cpu().numpy()[0]


def _colourize_matrix(values: np.ndarray, value_min: float, value_max: float) -> np.ndarray:
    if not np.isfinite(values).all() or not math.isfinite(value_min) or not math.isfinite(value_max):
        raise ValueError("C-scan color normalization requires finite values")
    span = value_max - value_min
    if span <= 0:
        span = 1.0
    normalized = np.clip((values - value_min) / span, 0.0, 1.0)
    rgb = np.empty((*values.shape, 3), dtype=np.uint8)
    for y in range(values.shape[0]):
        for x in range(values.shape[1]):
            rgb[y, x] = _jet(float(normalized[y, x]))
    return rgb


def _extract_cscan_plot(path: Path, shape: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 35)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    height, width = shape
    expected_ratio = width / height
    candidates: list[tuple[int, int, int, int, int]] = []
    for index in range(1, count):
        x, y, component_width, component_height, area = (
            int(value) for value in stats[index]
        )
        ratio = component_width / max(component_height, 1)
        if area >= rgb.shape[0] * rgb.shape[1] * 0.05 and abs(
            math.log(max(ratio, 1e-8) / expected_ratio)
        ) < 0.8:
            candidates.append((area, x, y, component_width, component_height))
    if not candidates:
        raise ValueError(f"{path}: could not isolate the colored inspection grid")
    _, x, y, component_width, component_height = max(candidates)
    plot = rgb[y:y + component_height, x:x + component_width]
    return cv2.resize(plot, (width, height), interpolation=cv2.INTER_AREA)


def _ssim_rgb(reference: np.ndarray, prediction: np.ndarray) -> float:
    if reference.shape != prediction.shape or reference.ndim != 3:
        raise ValueError("C-scan SSIM inputs must be matching RGB images")
    first = reference.astype(np.float32) / 255.0
    second = prediction.astype(np.float32) / 255.0
    mu_first = cv2.GaussianBlur(first, (11, 11), 1.5)
    mu_second = cv2.GaussianBlur(second, (11, 11), 1.5)
    first_sq = mu_first * mu_first
    second_sq = mu_second * mu_second
    cross = mu_first * mu_second
    var_first = cv2.GaussianBlur(first * first, (11, 11), 1.5) - first_sq
    var_second = cv2.GaussianBlur(second * second, (11, 11), 1.5) - second_sq
    covariance = cv2.GaussianBlur(first * second, (11, 11), 1.5) - cross
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * cross + c1) * (2 * covariance + c2)) / (
        (first_sq + second_sq + c1) * (var_first + var_second + c2)
    )
    return float(np.mean(score))


def _cscan_metrics(
    prediction: np.ndarray,
    sample: PlateSample,
    channel_index: int,
    reference_image: Path,
) -> dict[str, float]:
    reference_grid = sample.native_target[channel_index]
    reference_plot = _extract_cscan_plot(reference_image, reference_grid.shape)
    reference_crop = reference_plot[
        np.ix_(sample.crop_y_indices, sample.crop_x_indices)
    ]
    reference_values = reference_grid
    predicted_rgb = _colourize_matrix(
        prediction,
        float(reference_values.min()),
        float(reference_values.max()),
    )
    mae = float(
        np.mean(
            np.abs(
                reference_crop.astype(np.float32) / 255.0
                - predicted_rgb.astype(np.float32) / 255.0
            )
        )
    )
    return {"ssim": _ssim_rgb(reference_crop, predicted_rgb), "image_mae": mae}


def _save_comparison(
    sample: PlateSample,
    prediction: np.ndarray,
    output_path: Path,
    *,
    value_min: float,
    value_max: float,
) -> None:
    with Image.open(sample.image_path) as image:
        surface = image.convert("RGB")
    with Image.open(sample.dB_reference_image) as image:
        reference = image.convert("RGB")
    predicted = Image.fromarray(_colourize_matrix(prediction, value_min, value_max))

    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(surface)
    axes[0].set_title("Surface photo")
    axes[1].imshow(predicted)
    axes[1].set_title("Predicted dB C-scan")
    axes[2].imshow(reference)
    axes[2].set_title("Measured dB C-scan")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=140)
    plt.close(figure)


def _write_curves(curves: list[dict[str, float]], fold_dir: Path) -> None:
    csv_path = fold_dir / "epoch_losses.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=("epoch", "train_loss", "validation_loss", "learning_rate"),
        )
        writer.writeheader()
        writer.writerows(curves)
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot([row["epoch"] for row in curves], [row["train_loss"] for row in curves], label="train")
    axis.plot(
        [row["epoch"] for row in curves],
        [row["validation_loss"] for row in curves],
        label="validation",
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("L1 + 0.1 MSE (fold-scaled)")
    axis.legend()
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(fold_dir / "loss_curves.png", dpi=140)
    plt.close(figure)


def _save_checkpoint(
    path: Path,
    model: CompositeDamageModel,
    *,
    mean: np.ndarray,
    std: np.ndarray,
    fold: int,
    train_ids: list[str],
    validation_ids: list[str],
    test_ids: list[str],
    seed: int,
    epoch: int,
    best_validation_loss: float,
    architecture: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
    stale_epochs: int = 0,
    curves: list[dict[str, float]] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "architecture": architecture,
        "output_mean": mean.tolist(),
        "output_std": std.tolist(),
        "parameter_mode": "unknown",
        "parameter_encoders": {
            "material_classes": ["<unknown>"],
            "numeric_fields": ["thickness", "layup_code", "plies", "reserved"],
            "numeric_values": "zero sentinel; no verified metadata available during fit",
        },
        "seed": seed,
        "fold": fold,
        "split": {
            "train_plate_ids": train_ids,
            "validation_plate_ids": validation_ids,
            "held_out_plate_ids": test_ids,
        },
        "epoch": epoch,
        "best_validation_loss": best_validation_loss,
        "grid": {"height": 100, "width": 55, "x_min_mm": 0.0, "x_max_mm": 54.0, "y_min_mm": 10.0, "y_max_mm": 109.0},
    }
    if optimizer is not None and scheduler is not None:
        payload["optimizer"] = optimizer.state_dict()
        payload["scheduler"] = scheduler.state_dict()
        payload["stale_epochs"] = stale_epochs
        payload["curves"] = curves or []
        payload["rng_state"] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _channel_metrics(
    prediction: np.ndarray, reference: np.ndarray
) -> dict[str, dict[str, float]]:
    return {
        name: held_out_metrics(prediction[index], reference[index])
        for index, name in enumerate(("dB", "mV"))
    }


def _safe_mean_std(values: list[float]) -> dict[str, float | int | None]:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    if finite.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=0)),
        "n": int(finite.size),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def train(
    *,
    mapping_json: Path,
    output_dir: Path,
    epochs: int = 30,
    learning_rate: float = 2e-4,
    seed: int = 42,
    d_model: int = 128,
    folds: int = 5,
    resume: bool = False,
) -> dict[str, Any]:
    samples, xs_mm, ys_mm = load_reviewed_plates(mapping_json)
    if len(samples) < max(10, folds):
        raise ValueError(
            f"only {len(samples)} reviewed plates; at least {max(10, folds)} are required for this exploratory fit"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_output = ROOT / "outputs" / "generated_csv"
    cscan_output = ROOT / "outputs" / "generated_cscan"
    csv_output.mkdir(parents=True, exist_ok=True)
    cscan_output.mkdir(parents=True, exist_ok=True)

    sample_by_id = {sample.plate_id: sample for sample in samples}
    splits = k_fold_plate_splits(sample_by_id, folds=folds, seed=seed)
    architecture = {
        "d_model": d_model,
        "layers": 3,
        "heads": 4,
        "dropout": 0.1,
        "pretrained_resnet": True,
        "output_channels": 2,
    }
    all_results: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []

    for fold_index, (outer_train_ids, test_ids) in enumerate(splits):
        set_fixed_seed(seed + fold_index)
        rng = random.Random(seed + 1000 + fold_index)
        validation_count = max(1, round(len(outer_train_ids) * 0.2))
        validation_ids = sorted(rng.sample(outer_train_ids, validation_count))
        train_ids = sorted(set(outer_train_ids).difference(validation_ids))
        if set(train_ids) & set(validation_ids) or set(train_ids) & set(test_ids) or set(validation_ids) & set(test_ids):
            raise RuntimeError("train/validation/test plate split is not disjoint")

        train_targets = [sample_by_id[plate_id].target for plate_id in train_ids]
        train_stack = np.stack(train_targets, axis=0)
        mean = train_stack.mean(axis=(0, 2, 3)).astype(np.float32)
        std = train_stack.std(axis=(0, 2, 3)).clip(min=1e-5).astype(np.float32)
        model = _make_model(
            device=device,
            mean=mean,
            std=std,
            d_model=d_model,
            layers=3,
            heads=4,
            dropout=0.1,
        )
        optimizer = _optimizer_for(model, learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )
        fold_dir = output_dir / f"fold_{fold_index}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        best_path = fold_dir / "best.pt"
        last_path = fold_dir / "last.pt"
        best_loss = float("inf")
        stale_epochs = 0
        start_epoch = 0
        curves: list[dict[str, float]] = []

        if resume and last_path.is_file():
            saved = torch.load(last_path, map_location=device, weights_only=False)
            expected_split = {
                "train_plate_ids": train_ids,
                "validation_plate_ids": validation_ids,
                "held_out_plate_ids": test_ids,
            }
            if saved.get("split") != expected_split:
                raise ValueError(f"fold {fold_index}: resume checkpoint split differs")
            if saved.get("architecture") != architecture or saved.get("seed") != seed:
                raise ValueError(f"fold {fold_index}: resume checkpoint config differs")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            rng_state = saved.get("rng_state")
            if not isinstance(rng_state, dict):
                raise ValueError(f"fold {fold_index}: resume checkpoint has no RNG state")
            random.setstate(rng_state["python"])
            np.random.set_state(rng_state["numpy"])
            torch.set_rng_state(rng_state["torch"].cpu())
            if torch.cuda.is_available() and rng_state.get("cuda"):
                torch.cuda.set_rng_state_all(
                    [state.cpu() for state in rng_state["cuda"]]
                )
            start_epoch = int(saved["epoch"])
            best_loss = float(saved["best_validation_loss"])
            stale_epochs = int(saved.get("stale_epochs", 0))
            curves = list(saved.get("curves", []))

        criterion_l1 = nn.L1Loss()
        criterion_mse = nn.MSELoss()
        for epoch in range(start_epoch, epochs):
            model.train()
            _freeze_early_resnet_batch_norm(model)
            train_losses: list[float] = []
            for plate_id in train_ids:
                sample = sample_by_id[plate_id]
                image = _augment_image(_image_tensor(sample.image_path)).unsqueeze(0).to(device)
                target = _normalized_target(sample, mean, std).unsqueeze(0).to(device)
                parameters, material_ids = _unknown_parameter_inputs(device)
                prediction = model(
                    image,
                    parameters,
                    material_ids,
                    tuple(sample.target.shape[-2:]),
                )["normalized_output"]
                loss = criterion_l1(prediction, target) + 0.1 * criterion_mse(prediction, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))

            model.eval()
            validation_losses: list[float] = []
            with torch.no_grad():
                for plate_id in validation_ids:
                    sample = sample_by_id[plate_id]
                    image = _image_tensor(sample.image_path).unsqueeze(0).to(device)
                    target = _normalized_target(sample, mean, std).unsqueeze(0).to(device)
                    parameters, material_ids = _unknown_parameter_inputs(device)
                    prediction = model(
                        image,
                        parameters,
                        material_ids,
                        tuple(sample.target.shape[-2:]),
                    )["normalized_output"]
                    validation_loss = criterion_l1(prediction, target) + 0.1 * criterion_mse(
                        prediction, target
                    )
                    validation_losses.append(float(validation_loss.cpu()))

            train_loss = float(np.mean(train_losses))
            validation_loss = float(np.mean(validation_losses))
            scheduler.step(validation_loss)
            curves.append(
                {
                    "epoch": float(epoch + 1),
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                }
            )
            if validation_loss < best_loss:
                best_loss = validation_loss
                stale_epochs = 0
                _save_checkpoint(
                    best_path,
                    model,
                    mean=mean,
                    std=std,
                    fold=fold_index,
                    train_ids=train_ids,
                    validation_ids=validation_ids,
                    test_ids=test_ids,
                    seed=seed,
                    epoch=epoch + 1,
                    best_validation_loss=best_loss,
                    architecture=architecture,
                )
            else:
                stale_epochs += 1

            _save_checkpoint(
                last_path,
                model,
                mean=mean,
                std=std,
                fold=fold_index,
                train_ids=train_ids,
                validation_ids=validation_ids,
                test_ids=test_ids,
                seed=seed,
                epoch=epoch + 1,
                best_validation_loss=best_loss,
                architecture=architecture,
                optimizer=optimizer,
                scheduler=scheduler,
                stale_epochs=stale_epochs,
                curves=curves,
            )
            _write_curves(curves, fold_dir)
            print(
                f"fold={fold_index + 1}/{folds} epoch={epoch + 1} "
                f"train={train_loss:.6f} validation={validation_loss:.6f}"
            )
            if stale_epochs >= 8:
                break

        if not best_path.is_file():
            raise RuntimeError(f"fold {fold_index}: no best-validation checkpoint was saved")
        _write_curves(curves, fold_dir)
        best_checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_checkpoint["model"])
        model.eval()
        fold_train_loss = float(
            next(
                row["train_loss"]
                for row in reversed(curves)
                if int(row["epoch"]) == int(best_checkpoint["epoch"])
            )
        )
        fold_summaries.append(
            {
                "fold": fold_index,
                "train_plate_ids": train_ids,
                "validation_plate_ids": validation_ids,
                "held_out_plate_ids": test_ids,
                "best_epoch": int(best_checkpoint["epoch"]),
                "best_train_loss": fold_train_loss,
                "best_validation_loss": best_loss,
                "train_validation_gap": best_loss - fold_train_loss,
                "best_checkpoint": str(best_path),
                "last_checkpoint": str(last_path),
            }
        )

        baseline = mean_training_baseline(train_targets)
        for plate_id in test_ids:
            sample = sample_by_id[plate_id]
            prediction = _predict_physical(model, sample, device)
            reference = sample.target
            baseline_metrics = _channel_metrics(baseline, reference)
            model_metrics = _channel_metrics(prediction, reference)
            cscan_metrics = {
                "dB": _cscan_metrics(
                    prediction[0],
                    sample,
                    0,
                    sample.dB_reference_image,
                ),
                "mV": _cscan_metrics(
                    prediction[1],
                    sample,
                    1,
                    sample.mV_reference_image,
                ),
            }
            baseline_cscan_metrics = {
                "dB": _cscan_metrics(
                    baseline[0],
                    sample,
                    0,
                    sample.dB_reference_image,
                ),
                "mV": _cscan_metrics(
                    baseline[1],
                    sample,
                    1,
                    sample.mV_reference_image,
                ),
            }
            stem = f"fold_{fold_index}_{plate_id}"
            prediction_csv = csv_output / f"{stem}_prediction.csv"
            write_prediction_csv(
                prediction_csv,
                prediction[0],
                prediction[1],
                xs_mm=xs_mm,
                ys_mm=ys_mm,
            )
            db_png = cscan_output / f"{stem}_prediction_dB.png"
            mv_png = cscan_output / f"{stem}_prediction_mV.png"
            generate_cscan(prediction_csv, db_png, channel="dB")
            generate_cscan(prediction_csv, mv_png, channel="mV")
            _save_comparison(
                sample,
                prediction[0],
                cscan_output / f"{stem}_comparison.png",
                value_min=float(sample.native_target[0].min()),
                value_max=float(sample.native_target[0].max()),
            )
            all_results.append(
                {
                    "fold": fold_index,
                    "plate_id": plate_id,
                    "model_csv_metrics": model_metrics,
                    "mean_training_baseline_csv_metrics": baseline_metrics,
                    "model_cscan_metrics": cscan_metrics,
                    "mean_training_baseline_cscan_metrics": baseline_cscan_metrics,
                    "prediction_csv": str(prediction_csv),
                    "prediction_cscan_dB": str(db_png),
                    "prediction_cscan_mV": str(mv_png),
                    "comparison_figure": str(cscan_output / f"{stem}_comparison.png"),
                }
            )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def summarize(path: tuple[str, ...], metric: str) -> dict[str, float | int]:
        values: list[float] = []
        for row in all_results:
            value: Any = row
            for key in path:
                value = value[key]
            values.append(float(value[metric]))
        return _safe_mean_std(values)

    summary = {
        "model_csv": {
            channel: {
                metric: summarize(("model_csv_metrics", channel), metric)
                for metric in ("mae", "mse", "rmse", "spatial_correlation")
            }
            for channel in ("dB", "mV")
        },
        "mean_training_baseline_csv": {
            channel: {
                metric: summarize(("mean_training_baseline_csv_metrics", channel), metric)
                for metric in ("mae", "mse", "rmse", "spatial_correlation")
            }
            for channel in ("dB", "mV")
        },
        "model_cscan": {
            channel: {
                metric: summarize(("model_cscan_metrics", channel), metric)
                for metric in ("ssim", "image_mae")
            }
            for channel in ("dB", "mV")
        },
        "mean_training_baseline_cscan": {
            channel: {
                metric: summarize(("mean_training_baseline_cscan_metrics", channel), metric)
                for metric in ("ssim", "image_mae")
            }
            for channel in ("dB", "mV")
        },
    }
    report: dict[str, Any] = _json_safe({
        "status": "exploratory_image_conditioned_cross_validation",
        "seed": seed,
        "device": str(device),
        "plate_count": len(samples),
        "fold_count": folds,
        "grid": {
            "height_y": int(ys_mm.size),
            "width_x": int(xs_mm.size),
            "x_min_mm": float(xs_mm.min()),
            "x_max_mm": float(xs_mm.max()),
            "y_min_mm": float(ys_mm.min()),
            "y_max_mm": float(ys_mm.max()),
            "method": "crop to shared physical coordinate intersection; no interpolation",
        },
        "parameters": {
            "mode": "unknown sentinel for every plate",
            "reason": "verified material, specimen thickness, layup and ply-count labels are not available",
            "parameter_only_ablation": "not estimable; the input metadata has no verified variation",
            "model_learns_from": "surface image; the appended parameter token is the explicit unknown category",
        },
        "loss": "L1 + 0.1 * MSE on fold-standardized dB and mV targets",
        "optimizer": "AdamW; ResNet18 layer3/layer4 at 0.05x learning rate; earlier layers frozen",
        "augmentation": "training only: brightness/contrast jitter and mild Gaussian noise; no geometric transforms",
        "baseline_b": "not run; no verified layup/material metadata for similarity matching",
        "folds": fold_summaries,
        "per_plate": all_results,
        "summary": summary,
    })
    report_path = output_dir / "training_results.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    metrics_path = output_dir / "per_plate_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as target:
        fields = (
            "fold",
            "plate_id",
            "model_db_mae",
            "baseline_db_mae",
            "model_mv_mae",
            "baseline_mv_mae",
            "model_db_cscan_ssim",
            "baseline_db_cscan_ssim",
            "model_db_cscan_image_mae",
            "baseline_db_cscan_image_mae",
            "prediction_csv",
        )
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for row in all_results:
            writer.writerow(
                {
                    "fold": row["fold"],
                    "plate_id": row["plate_id"],
                    "model_db_mae": row["model_csv_metrics"]["dB"]["mae"],
                    "baseline_db_mae": row["mean_training_baseline_csv_metrics"]["dB"]["mae"],
                    "model_mv_mae": row["model_csv_metrics"]["mV"]["mae"],
                    "baseline_mv_mae": row["mean_training_baseline_csv_metrics"]["mV"]["mae"],
                    "model_db_cscan_ssim": row["model_cscan_metrics"]["dB"]["ssim"],
                    "baseline_db_cscan_ssim": row["mean_training_baseline_cscan_metrics"]["dB"]["ssim"],
                    "model_db_cscan_image_mae": row["model_cscan_metrics"]["dB"]["image_mae"],
                    "baseline_db_cscan_image_mae": row["mean_training_baseline_cscan_metrics"]["dB"]["image_mae"],
                    "prediction_csv": row["prediction_csv"],
                }
            )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mapping-json",
        type=Path,
        default=ROOT / "outputs" / "step1_data_check" / "reviewed_mapping_report.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "models" / "checkpoints" / "composite_cv5",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    report = train(
        mapping_json=args.mapping_json,
        output_dir=args.output_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
        d_model=args.d_model,
        folds=args.folds,
        resume=args.resume,
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
