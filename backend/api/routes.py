"""FastAPI routes for inspection generation and downloads."""

from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from app.preprocessing.image_processor import load_surface_image
from backend.reports.inspection_report import (
    InspectionReportError,
    create_inspection_package,
    generate_inspection_report,
    read_inspection_metadata,
)


router = APIRouter(prefix="/api")
ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs"
INSPECTIONS_ROOT = OUTPUT_ROOT / "inspections"
CHECKPOINT_CANDIDATES = (
    ROOT / "models" / "composite_damage_best.pt",
    ROOT / "models" / "checkpoints" / "composite_damage_best.pt",
)
EXPERIMENTAL_CHECKPOINT_ENV = "COMPOSITE_EXPERIMENTAL_CHECKPOINT"


def find_checkpoint() -> Path | None:
    deployment_checkpoint = next(
        (path for path in CHECKPOINT_CANDIDATES if path.is_file()),
        None,
    )
    if deployment_checkpoint is not None:
        return deployment_checkpoint

    configured = os.environ.get(EXPERIMENTAL_CHECKPOINT_ENV)
    if not configured:
        return None
    experimental_checkpoint = Path(configured).expanduser()
    if not experimental_checkpoint.is_absolute():
        experimental_checkpoint = ROOT / experimental_checkpoint
    experimental_checkpoint = experimental_checkpoint.resolve()
    if not experimental_checkpoint.is_file():
        raise FileNotFoundError(
            f"{EXPERIMENTAL_CHECKPOINT_ENV} points to a missing file: "
            f"{experimental_checkpoint}"
        )
    return experimental_checkpoint


def checkpoint_mode(checkpoint: Path | None) -> str:
    if checkpoint is None:
        return "unavailable"
    resolved_checkpoint = checkpoint.resolve()
    if any(path.resolve() == resolved_checkpoint for path in CHECKPOINT_CANDIDATES):
        return "deployment"
    return "exploratory_demo"


def _inspection_directory(inspection_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", inspection_id):
        raise HTTPException(status_code=404, detail="inspection not found")
    directory = (INSPECTIONS_ROOT / inspection_id).resolve()
    try:
        directory.relative_to(INSPECTIONS_ROOT.resolve())
    except ValueError as error:
        raise HTTPException(status_code=404, detail="inspection not found") from error
    if not directory.is_dir():
        raise HTTPException(status_code=404, detail="inspection not found")
    return directory


def _write_metadata(inspection_dir: Path, metadata: dict[str, object]) -> None:
    path = inspection_dir / "metadata.json"
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")


def _project_relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


async def event_stream(
    image_bytes: bytes,
    image_name: str,
    material: str | None,
    thickness_mm: float | None,
    layup: str | None,
    plies: int | None,
    target_shape: tuple[int, int],
    component_id: str,
    inspection_depth_mm: float | None,
) -> AsyncIterator[bytes]:
    inspection_id = uuid.uuid4().hex
    report_id = f"RPT-{uuid.uuid4().hex[:12].upper()}"
    run_dir = INSPECTIONS_ROOT / inspection_id
    run_dir.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    suffix = Path(image_name).suffix.lower() or ".png"
    surface_path = run_dir / f"uploaded_surface{suffix}"
    surface_path.write_bytes(image_bytes)
    yield _event("upload", "complete", {"inspection_id": inspection_id})

    yield _event("preprocessing", "active", {})
    try:
        load_surface_image(surface_path)
    except (OSError, ValueError) as error:
        yield _event("preprocessing", "failed", {"error": str(error)})
        return
    yield _event("preprocessing", "complete", {"surface": str(surface_path)})

    checkpoint = find_checkpoint()
    if checkpoint is None:
        yield _event(
            "feature_extraction",
            "blocked",
            {"error": "No trained composite checkpoint is available"},
        )
        yield _event(
            "complete",
            "failed",
            {"disclaimer": "Prediction is a model estimate, not a real inspection."},
        )
        return

    model_mode = checkpoint_mode(checkpoint)
    import torch
    from backend.model.inference import CompositeInferenceEngine

    try:
        engine = CompositeInferenceEngine(checkpoint)
    except (OSError, RuntimeError, ValueError) as error:
        yield _event("feature_extraction", "failed", {"error": str(error)})
        yield _event("complete", "failed", {"error": str(error)})
        return

    parameters = torch.zeros((1, 4), dtype=torch.float32)
    material_ids = torch.tensor([0], dtype=torch.long)
    progress_events: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    active_step: list[str | None] = [None]

    def report_progress(step: str, status: str) -> None:
        if status == "active":
            active_step[0] = step
        elif status == "complete" and active_step[0] == step:
            active_step[0] = None
        loop.call_soon_threadsafe(progress_events.put_nowait, (step, status))

    def run_prediction():
        try:
            return engine.predict(
                surface_path,
                parameters=parameters,
                material_ids=material_ids,
                target_shape=target_shape,
                output_csv=run_dir / "generated_prediction.csv",
                output_cscan=run_dir / "generated_cscan.png",
                progress_callback=report_progress,
            )
        finally:
            loop.call_soon_threadsafe(progress_events.put_nowait, None)

    prediction_task = asyncio.create_task(asyncio.to_thread(run_prediction))
    while True:
        progress = await progress_events.get()
        if progress is None:
            break
        step, status = progress
        data = {"shape": list(target_shape)} if step == "cnn_generation" and status == "complete" else {}
        yield _event(step, status, data)

    try:
        inference = await prediction_task
    except (OSError, RuntimeError, ValueError) as error:
        failed_step = active_step[0] or "cnn_generation"
        yield _event(failed_step, "failed", {"error": str(error)})
        yield _event(
            "complete",
            "failed",
            {
                "error": str(error),
                "disclaimer": "Prediction is a model estimate, not a real inspection.",
            },
        )
        return

    metadata: dict[str, object] = {
        "schema_version": 1,
        "inspection_id": inspection_id,
        "report_id": report_id,
        "created_at": created_at,
        "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "component_id": component_id,
        "inspection_depth_mm": inspection_depth_mm,
        "parameters": {
            "material": material,
            "thickness_mm": thickness_mm,
            "layup": layup,
            "plies": plies,
        },
        "model_parameter_mode": inference.parameter_mode,
        "inference_mode": model_mode,
        "parameter_limitation": (
            "Material, thickness, layup, and ply inputs are recorded but not used "
            "because this checkpoint was trained with unknown metadata."
        ),
        "model": {
            **engine.checkpoint_info,
            "checkpoint": _project_relative(checkpoint),
            "checkpoint_mode": model_mode,
            "architecture": (
                "ResNet18 feature tokenizer > Transformer Encoder > CNN Generator"
            ),
            "layers": engine.checkpoint_info["architecture"].get("layers"),
            "d_model": engine.checkpoint_info["architecture"].get("d_model"),
            "heads": engine.checkpoint_info["architecture"].get("heads"),
        },
        "grid": {
            "height": inference.target_shape[0],
            "width": inference.target_shape[1],
            "x_min_mm": inference.cscan_metadata["x_min_mm"],
            "x_max_mm": inference.cscan_metadata["x_max_mm"],
            "y_min_mm": inference.cscan_metadata["y_min_mm"],
            "y_max_mm": inference.cscan_metadata["y_max_mm"],
        },
        "cscan": inference.cscan_metadata,
        "assets": {
            "surface": _project_relative(surface_path),
            "csv": _project_relative(inference.csv_path),
            "cscan": _project_relative(inference.cscan_path),
        },
        "report": {"status": "pending", "error": None},
        "disclaimer": "Prediction is a model estimate, not a real inspection.",
    }
    _write_metadata(run_dir, metadata)

    yield _event("report_generation", "active", {"report_id": report_id})
    try:
        report_path = generate_inspection_report(run_dir, metadata)
    except (OSError, ValueError, TypeError, KeyError) as error:
        metadata["report"] = {"status": "failed", "error": str(error)}
        _write_metadata(run_dir, metadata)
        yield _event("report_generation", "failed", {"error": str(error)})
        report_url = None
        report_error = str(error)
    else:
        metadata["report"] = {
            "status": "generated",
            "path": _project_relative(report_path),
            "error": None,
        }
        _write_metadata(run_dir, metadata)
        yield _event(
            "report_generation",
            "complete",
            {"report_id": report_id, "report": str(report_path)},
        )
        report_url = f"/api/inspection/{inspection_id}/report"
        report_error = None

    yield _event(
        "complete",
        "complete",
        {
            "inspection_id": inspection_id,
            "report_id": report_id,
            "surface": str(surface_path),
            "csv": str(inference.csv_path),
            "cscan": str(inference.cscan_path),
            "report": report_url,
            "package": f"/api/inspection/{inspection_id}/package",
            "report_status": metadata["report"]["status"],
            "report_error": report_error,
            "parameters": {
                "material": material,
                "thickness_mm": thickness_mm,
                "layup": layup,
                "plies": plies,
            },
            "component_id": component_id,
            "inspection_depth_mm": inspection_depth_mm,
            "metadata": inference.cscan_metadata,
            "model_parameter_mode": inference.parameter_mode,
            "inference_mode": model_mode,
            "parameter_limitation": metadata["parameter_limitation"],
            "disclaimer": "Prediction is a model estimate, not a real inspection.",
        },
    )


def _event(step: str, status: str, data: dict[str, object]) -> bytes:
    payload = {"step": step, "status": status, **data}
    return (json.dumps(payload) + "\n").encode("utf-8")


@router.post("/inspections/generate")
async def generate_inspection(
    surface_image: UploadFile = File(...),
    material: str | None = Form(None),
    thickness_mm: float | None = Form(None),
    layup: str | None = Form(None),
    plies: int | None = Form(None),
    component_id: str = Form(""),
    inspection_depth_mm: float | None = Form(None),
    grid_height: int = Form(100),
    grid_width: int = Form(55),
) -> StreamingResponse:
    if thickness_mm is not None and thickness_mm <= 0:
        raise HTTPException(status_code=400, detail="thickness_mm must be positive")
    if plies is not None and plies < 1:
        raise HTTPException(status_code=400, detail="plies must be at least 1")
    if inspection_depth_mm is not None and inspection_depth_mm <= 0:
        raise HTTPException(status_code=400, detail="inspection_depth_mm must be positive")
    if grid_height < 1 or grid_width < 1:
        raise HTTPException(status_code=400, detail="grid dimensions must be positive")
    image_bytes = await surface_image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="surface image is empty")
    return StreamingResponse(
        event_stream(
            image_bytes,
            surface_image.filename or "surface.png",
            material.strip() if material else None,
            thickness_mm,
            layup.strip() if layup else None,
            plies,
            (grid_height, grid_width),
            component_id.strip(),
            inspection_depth_mm,
        ),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/inspections")
async def list_inspections() -> dict[str, object]:
    records: list[dict[str, object]] = []
    if not INSPECTIONS_ROOT.is_dir():
        return {"inspections": records}
    for directory in sorted(
        (path for path in INSPECTIONS_ROOT.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ):
        metadata_path = directory / "metadata.json"
        if not metadata_path.is_file():
            continue
        metadata = read_inspection_metadata(directory)
        inspection_id = str(metadata.get("inspection_id", directory.name))
        report_available = (directory / "inspection_report.pdf").is_file()
        records.append(
            {
                "inspection_id": inspection_id,
                "report_id": metadata.get("report_id"),
                "created_at": metadata.get("created_at"),
                "component_id": metadata.get("component_id"),
                "inference_mode": metadata.get("inference_mode", "unknown"),
                "parameters": metadata.get("parameters", {}),
                "report_status": (
                    "generated" if report_available else metadata.get("report", {}).get("status", "pending")
                ),
                "report_url": (
                    f"/api/inspection/{inspection_id}/report" if report_available else None
                ),
                "package_url": (
                    f"/api/inspection/{inspection_id}/package" if report_available else None
                ),
                "surface_url": f"/api/inspections/{inspection_id}/assets/surface",
                "csv_url": f"/api/inspections/{inspection_id}/assets/csv",
                "cscan_url": f"/api/inspections/{inspection_id}/assets/cscan",
            }
        )
    return {"inspections": records}


@router.get("/inspections/{inspection_id}/assets/{asset_name}")
async def download_inspection_asset(inspection_id: str, asset_name: str):
    directory = _inspection_directory(inspection_id)
    if asset_name not in {"surface", "csv", "cscan"}:
        raise HTTPException(status_code=404, detail="inspection asset not found")
    metadata = read_inspection_metadata(directory)
    assets = metadata.get("assets")
    if not isinstance(assets, dict) or not isinstance(assets.get(asset_name), str):
        raise HTTPException(status_code=404, detail="inspection asset not found")
    path = (ROOT / assets[asset_name]).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError as error:
        raise HTTPException(status_code=404, detail="inspection asset not found") from error
    if not path.is_file():
        raise HTTPException(status_code=404, detail="inspection asset not found")
    disposition = "inline" if asset_name in {"surface", "cscan"} else "attachment"
    return FileResponse(
        path,
        filename=path.name,
        content_disposition_type=disposition,
    )


@router.get("/inspection/{inspection_id}/report")
async def download_inspection_report(inspection_id: str):
    directory = _inspection_directory(inspection_id)
    report_path = directory / "inspection_report.pdf"
    if not report_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Inspection report is unavailable; retry generation with POST /api/inspection/{inspection_id}/report",
        )
    return FileResponse(
        report_path,
        media_type="application/pdf",
        filename=f"inspection_{inspection_id}_report.pdf",
    )


@router.post("/inspection/{inspection_id}/report")
async def retry_inspection_report(inspection_id: str) -> dict[str, object]:
    directory = _inspection_directory(inspection_id)
    metadata = read_inspection_metadata(directory)
    try:
        report_path = generate_inspection_report(directory, metadata)
    except (InspectionReportError, OSError, ValueError, TypeError, KeyError) as error:
        metadata["report"] = {"status": "failed", "error": str(error)}
        _write_metadata(directory, metadata)
        raise HTTPException(status_code=500, detail=f"Report generation failed: {error}") from error
    metadata["report"] = {
        "status": "generated",
        "path": _project_relative(report_path),
        "error": None,
    }
    _write_metadata(directory, metadata)
    return {
        "status": "generated",
        "report_id": metadata.get("report_id"),
        "report_url": f"/api/inspection/{inspection_id}/report",
    }


@router.get("/inspection/{inspection_id}/package")
async def download_inspection_package(inspection_id: str):
    directory = _inspection_directory(inspection_id)
    metadata = read_inspection_metadata(directory)
    try:
        package_path = create_inspection_package(directory, metadata)
    except InspectionReportError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=500, detail=f"Could not create inspection package: {error}") from error
    return FileResponse(
        package_path,
        media_type="application/zip",
        filename=f"inspection_{inspection_id}_package.zip",
    )


@router.get("/files")
async def download_file(path: str):
    candidate = Path(path).resolve()
    root = ROOT.resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=403, detail="file is outside the workspace")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(candidate)
