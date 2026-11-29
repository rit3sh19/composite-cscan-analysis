"""Application pipeline for conditioned inspection CSV and C-scan generation."""

from __future__ import annotations

import json
from pathlib import Path

from .baseline import generate_baseline_csv
from .cscan import generate_cscan
from .hqgan_adapter import generate_with_hqgan
from .plate_visualization import export_plate_visualization
from .raw_reference import generate_raw_reference
from .validation import GenerationRequest, validate_request


def generate(
    request: GenerationRequest,
    output_dir: Path,
    *,
    model: str,
    checkpoint: Path,
) -> dict[str, object]:
    validate_request(request)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "generated_plate.csv"
    if model == "raw_reference":
        reference = generate_raw_reference(
            request,
            output_dir,
            data_root=Path("data"),
        )
        generated_csv = output_dir / reference.get("generated_csv", "generated_plate.csv")
        visualization = export_plate_visualization(
            generated_csv,
            output_dir / "plate_visualization.json",
            metadata={"mode": "mode_b", "source": "raw_reference"},
        )
        result = {
            "status": "complete",
            "input": {
                "surface_image": request.surface_image.as_posix(),
                "material": request.material,
                "thickness_mm": request.thickness_mm,
                "damage_width_mm": request.damage_width_mm,
                "damage_height_mm": request.damage_height_mm,
                "damage_location": request.damage_location,
                "seed": request.seed,
            },
            **reference,
            "plate_visualization": visualization,
        }
        (output_dir / "inspection_report.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result
    if model == "hqgan":
        hqgan_report = generate_with_hqgan(
            checkpoint=checkpoint,
            request=request,
            output_dir=output_dir,
        )
        generated_csv = Path(hqgan_report.get("generated_csv", output_dir / "generated_plate.csv"))
        visualization = export_plate_visualization(
            generated_csv,
            output_dir / "plate_visualization.json",
            metadata={"mode": "mode_b", "source": "hqgan"},
        )
        result = {
            "status": "complete",
            "input": {
                "surface_image": request.surface_image.as_posix(),
                "material": request.material,
                "thickness_mm": request.thickness_mm,
                "damage_width_mm": request.damage_width_mm,
                "damage_height_mm": request.damage_height_mm,
                "damage_location": request.damage_location,
                "seed": request.seed,
            },
            "generated_csv": hqgan_report.get("generated_csv"),
            "prediction_id": hqgan_report.get("prediction_id"),
            "model": hqgan_report.get("model"),
            "grid_shape": hqgan_report.get("grid_shape"),
            "warnings": hqgan_report.get("warnings", []),
            "metadata_path": hqgan_report.get("metadata_path"),
            "plate_visualization": visualization,
            "note": "Compatibility HQGAN generation using the retained checkpoint; not a recovered original HQGAN model.",
        }
        (output_dir / "inspection_report.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result
    if model != "baseline":
        raise ValueError("model must be baseline, raw_reference, or hqgan")
    model_info = generate_baseline_csv(request, csv_path)
    cscan_info = generate_cscan(csv_path, output_dir / "predicted_cscan.png")
    visualization = export_plate_visualization(
        csv_path,
        output_dir / "plate_visualization.json",
        metadata={"mode": "mode_b", "source": "baseline"},
    )
    result = {
        "status": "complete",
        "model": model_info,
        "input": {
            "surface_image": request.surface_image.as_posix(),
            "material": request.material,
            "thickness_mm": request.thickness_mm,
            "damage_width_mm": request.damage_width_mm,
            "damage_height_mm": request.damage_height_mm,
            "damage_location": request.damage_location,
            "seed": request.seed,
        },
        "generated_csv": csv_path.as_posix(),
        "predicted_cscan": cscan_info,
        "plate_visualization": visualization,
        "note": "Baseline output; not a trained HQGAN prediction.",
    }
    (output_dir / "inspection_report.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result
