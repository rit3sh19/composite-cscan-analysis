"""Surface-image validation and deterministic preprocessing for inference/training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_surface_image(path: Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"{path}: unsupported surface-image format")
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if rgb.shape[0] < 16 or rgb.shape[1] < 16:
        raise ValueError(f"{path}: surface image is too small")
    return rgb


def preprocess_surface_image(
    path: Path,
    *,
    size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    image = load_surface_image(path)
    pil_image = Image.fromarray(image)
    resized = pil_image.resize((size[1], size[0]), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    return (array - mean) / std
