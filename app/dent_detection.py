"""Run a supplied, trained YOLO dent detector on surface photos."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def discover_image_paths(source: Path) -> list[Path]:
    if not source.exists():
        raise FileNotFoundError(f"dent-detection source does not exist: {source}")
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"unsupported image format: {source.suffix}")
        paths = [source]
    elif source.is_dir():
        paths = sorted(
            path
            for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    else:
        raise ValueError(f"dent-detection source must be an image or directory: {source}")
    if not paths:
        raise ValueError(f"no supported images found in: {source}")
    for path in paths:
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, ValueError) as error:
            raise ValueError(f"cannot read image {path}: {error}") from error
    return paths


def _as_list(value: Any) -> list[Any]:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value


def _class_name(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), class_id)))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def run_dent_detection(
    weights: Path,
    source: Path,
    output_dir: Path,
    confidence: float = 0.25,
    image_size: int = 640,
    model: Any | None = None,
) -> dict[str, Any]:
    """Detect dents and save annotated images plus a machine-readable report.

    ``model`` is injectable for tests; normal callers should leave it unset so
    the Ultralytics model is loaded from ``weights``.
    """
    if not weights.is_file():
        raise FileNotFoundError(
            f"YOLO weights not found: {weights}. Supply a trained dent checkpoint."
        )
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if image_size <= 0:
        raise ValueError("image size must be positive")
    image_paths = discover_image_paths(source)
    if model is None:
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Ultralytics is required for YOLO inference. Install it in the selected "
                "Python environment; no detector was run."
            ) from error
        model = YOLO(str(weights))

    model_names = getattr(model, "names", {})
    if isinstance(model_names, dict):
        class_names = [str(name).lower() for name in model_names.values()]
    elif isinstance(model_names, (list, tuple)):
        class_names = [str(name).lower() for name in model_names]
    else:
        class_names = []
    if "dent" not in class_names:
        raise ValueError(
            "the supplied YOLO weights do not declare a class named 'dent'; "
            "use a checkpoint trained with this project's dent dataset config"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    image_output_dir = output_dir / "images"
    image_output_dir.mkdir(parents=True, exist_ok=True)
    detections_by_image: list[dict[str, Any]] = []
    names = getattr(model, "names", {})
    for image_path in image_paths:
        try:
            results = model.predict(
                source=str(image_path),
                conf=confidence,
                imgsz=image_size,
                verbose=False,
            )
        except Exception as error:
            raise RuntimeError(f"YOLO inference failed for {image_path}: {error}") from error
        if not results:
            raise RuntimeError(f"YOLO returned no result for image: {image_path}")
        result = results[0]
        result_names = getattr(result, "names", names)
        boxes = getattr(result, "boxes", None)
        image_detections: list[dict[str, Any]] = []
        if boxes is not None and len(boxes):
            coordinates = _as_list(boxes.xyxy)
            scores = _as_list(boxes.conf)
            classes = _as_list(boxes.cls)
            for box, score, class_value in zip(coordinates, scores, classes):
                class_id = int(class_value)
                class_name = _class_name(result_names, class_id)
                image_detections.append(
                    {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": float(score),
                        "bbox_xyxy_px": [float(value) for value in box],
                    }
                )
        relative_path = (
            image_path.relative_to(source).as_posix()
            if source.is_dir()
            else image_path.name
        )
        annotated_path = image_output_dir / Path(relative_path)
        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            plotted = result.plot()
            Image.fromarray(plotted[:, :, ::-1]).save(annotated_path)
        except Exception as error:
            raise RuntimeError(
                f"could not save annotated image for {image_path}: {error}"
            ) from error
        detections_by_image.append(
            {
                "source": str(image_path),
                "annotated_image": str(annotated_path),
                "detection_count": len(image_detections),
                "detections": image_detections,
            }
        )

    report: dict[str, Any] = {
        "status": "complete",
        "model_weights": str(weights),
        "source": str(source),
        "image_count": len(detections_by_image),
        "detection_count": sum(
            item["detection_count"] for item in detections_by_image
        ),
        "confidence_threshold": confidence,
        "image_size": image_size,
        "images": detections_by_image,
        "note": "Detections are model outputs and require human/inspection verification.",
        "report_path": str(output_dir / "detections.json"),
    }
    report_path = output_dir / "detections.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
