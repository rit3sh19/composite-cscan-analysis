"""Stage-based dataset processing for plate inventory, metadata extraction, and feature generation."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.cscan import load_measurement_csv
from tools.build_dataset_index import build_plate_inventory


@dataclass
class StageResult:
    name: str
    description: str
    success: bool
    output_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ProcessingStage:
    name: str
    description: str

    def run(self, data_root: Path, output_dir: Path) -> StageResult:
        raise NotImplementedError


class DatasetInventoryStage(ProcessingStage):
    name = "dataset_inventory"
    description = "Build the plate inventory from retained raw inspection assets."

    def run(self, data_root: Path, output_dir: Path) -> StageResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        inventory = build_plate_inventory(data_root)
        output_path = output_dir / "plate_inventory.csv"
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=("plate_id", "surface_image", "dB_csv", "mV_csv", "ply_files", "cscan_image"),
            )
            writer.writeheader()
            for record in inventory:
                writer.writerow(
                    {
                        "plate_id": record["plate_id"],
                        "surface_image": record["surface_image"],
                        "dB_csv": record["dB_csv"],
                        "mV_csv": record["mV_csv"],
                        "ply_files": "; ".join(record["ply_files"]),
                        "cscan_image": record["cscan_image"],
                    }
                )
        return StageResult(
            name=self.name,
            description=self.description,
            success=True,
            output_path=output_path,
            metadata={"records": len(inventory)},
        )


class DataValidationStage(ProcessingStage):
    name = "data_validation"
    description = "Validate that every inventory plate has a readable dB/mV pair and a usable shape."

    def run(self, data_root: Path, output_dir: Path) -> StageResult:
        inventory_path = output_dir / "plate_inventory.csv"
        if not inventory_path.is_file():
            raise FileNotFoundError("dataset inventory is missing; run dataset_inventory first")

        valid_rows: list[dict[str, Any]] = []
        invalid_rows: list[dict[str, str]] = []
        with inventory_path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            for row in reader:
                plate_id = (row.get("plate_id") or "").strip()
                if not plate_id:
                    continue
                dB_csv = (row.get("dB_csv") or "").strip()
                mv_csv = (row.get("mV_csv") or "").strip()
                if not dB_csv or not mv_csv:
                    invalid_rows.append({"plate_id": plate_id, "reason": "missing_pair"})
                    continue
                db_path = data_root.parent / dB_csv
                mv_path = data_root.parent / mv_csv
                if not db_path.is_file() or not mv_path.is_file():
                    invalid_rows.append({"plate_id": plate_id, "reason": "missing_files"})
                    continue
                try:
                    db_grid = load_measurement_csv(db_path)
                    mv_grid = load_measurement_csv(mv_path)
                    if db_grid.matrix and mv_grid.matrix and len(db_grid.matrix) != len(mv_grid.matrix):
                        invalid_rows.append({"plate_id": plate_id, "reason": "shape_mismatch"})
                        continue
                    valid_rows.append({
                        "plate_id": plate_id,
                        "dB_csv": dB_csv,
                        "mV_csv": mv_csv,
                        "dB_rows": len(db_grid.matrix),
                        "dB_cols": len(db_grid.matrix[0]) if db_grid.matrix else 0,
                        "mV_rows": len(mv_grid.matrix),
                        "mV_cols": len(mv_grid.matrix[0]) if mv_grid.matrix else 0,
                    })
                except ValueError:
                    invalid_rows.append({"plate_id": plate_id, "reason": "unreadable_csv"})
        output_path = output_dir / "data_validation_report.json"
        output_path.write_text(json.dumps({"valid_rows": valid_rows, "invalid_rows": invalid_rows}, indent=2), encoding="utf-8")
        return StageResult(
            name=self.name,
            description=self.description,
            success=True,
            output_path=output_path,
            metadata={"valid_records": len(valid_rows), "invalid_records": len(invalid_rows)},
        )


class PlateMetadataExtractionStage(ProcessingStage):
    name = "metadata_extraction"
    description = "Extract plate metadata hints from CSV, surface image, and folder naming conventions."

    def run(self, data_root: Path, output_dir: Path) -> StageResult:
        inventory_path = output_dir / "plate_inventory.csv"
        if not inventory_path.is_file():
            raise FileNotFoundError("dataset inventory is missing; run dataset_inventory first")

        records: list[dict[str, Any]] = []
        with inventory_path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            for row in reader:
                plate_id = (row.get("plate_id") or "").strip()
                dB_csv = (row.get("dB_csv") or "").strip()
                mv_csv = (row.get("mV_csv") or "").strip()
                if not plate_id or not dB_csv or not mv_csv:
                    continue
                folder_name = Path(row.get("surface_image", "")).parts[0] if row.get("surface_image") else ""
                material_hint = "unknown"
                if "NC" in plate_id or "WPM" in plate_id or "YPM" in plate_id:
                    material_hint = "CFRP"
                thickness_hint = None
                for token in plate_id.split("-"):
                    if token.endswith("MM"):
                        try:
                            thickness_hint = float(token[:-2])
                            break
                        except ValueError:
                            continue
                damage_hint = "unknown"
                if any(token in plate_id.lower() for token in ("damage", "hole", "limited", "wpm")):
                    damage_hint = "localized_defect"
                records.append(
                    {
                        "plate_id": plate_id,
                        "material_hint": material_hint,
                        "thickness_mm": thickness_hint,
                        "damage_hint": damage_hint,
                        "surface_image": row.get("surface_image", ""),
                        "dB_csv": row.get("dB_csv", ""),
                        "mV_csv": row.get("mV_csv", ""),
                        "ply_files": row.get("ply_files", ""),
                        "source_folder": folder_name,
                    }
                )
        output_path = output_dir / "plate_metadata.json"
        output_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        return StageResult(
            name=self.name,
            description=self.description,
            success=True,
            output_path=output_path,
            metadata={"records": len(records)},
        )


class TrainingPreparationStage(ProcessingStage):
    name = "training_preparation"
    description = "Build an offline training manifest from validated plates and native grid statistics."

    def run(self, data_root: Path, output_dir: Path) -> StageResult:
        inventory_path = output_dir / "plate_inventory.csv"
        if not inventory_path.is_file():
            raise FileNotFoundError("dataset inventory is missing; run dataset_inventory first")

        training_rows: list[dict[str, Any]] = []
        with inventory_path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            for row in reader:
                plate_id = (row.get("plate_id") or "").strip()
                dB_csv = (row.get("dB_csv") or "").strip()
                mv_csv = (row.get("mV_csv") or "").strip()
                if not plate_id or not dB_csv or not mv_csv:
                    continue
                db_path = data_root.parent / dB_csv
                mv_path = data_root.parent / mv_csv
                if not db_path.is_file() or not mv_path.is_file():
                    continue
                db_grid = load_measurement_csv(db_path)
                mv_grid = load_measurement_csv(mv_path)
                db_values = [float(value) for row_values in db_grid.matrix for value in row_values]
                mv_values = [float(value) for row_values in mv_grid.matrix for value in row_values]
                if not db_values or not mv_values:
                    continue
                training_rows.append(
                    {
                        "plate_id": plate_id,
                        "material_hint": "CFRP" if any(token in plate_id for token in ("NC", "WP", "YP")) else "unknown",
                        "surface_image": row.get("surface_image", ""),
                        "dB_csv": dB_csv,
                        "mV_csv": mv_csv,
                        "shape": [len(db_grid.matrix), len(db_grid.matrix[0])] if db_grid.matrix else [0, 0],
                        "dB_mean": sum(db_values) / len(db_values),
                        "dB_std": (sum((v - (sum(db_values) / len(db_values))) ** 2 for v in db_values) / len(db_values)) ** 0.5,
                        "mV_mean": sum(mv_values) / len(mv_values),
                        "mV_std": (sum((v - (sum(mv_values) / len(mv_values))) ** 2 for v in mv_values) / len(mv_values)) ** 0.5,
                    }
                )
        output_path = output_dir / "training_manifest.json"
        output_path.write_text(json.dumps(training_rows, indent=2), encoding="utf-8")
        return StageResult(
            name=self.name,
            description=self.description,
            success=True,
            output_path=output_path,
            metadata={"records": len(training_rows)},
        )


class FeatureExtractionStage(ProcessingStage):
    name = "feature_extraction"
    description = "Compute summary statistics from each paired dB/mV grid for training preparation."

    def run(self, data_root: Path, output_dir: Path) -> StageResult:
        inventory_path = output_dir / "plate_inventory.csv"
        if not inventory_path.is_file():
            raise FileNotFoundError("dataset inventory is missing; run dataset_inventory first")

        feature_records: list[dict[str, Any]] = []
        with inventory_path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            for row in reader:
                plate_id = (row.get("plate_id") or "").strip()
                db_csv = (row.get("dB_csv") or "").strip()
                mv_csv = (row.get("mV_csv") or "").strip()
                if not plate_id or not db_csv or not mv_csv:
                    continue
                db_path = data_root.parent / db_csv
                mv_path = data_root.parent / mv_csv
                if not db_path.is_file() or not mv_path.is_file():
                    continue
                db_grid = load_measurement_csv(db_path)
                mv_grid = load_measurement_csv(mv_path)
                db_values = [value for row_values in db_grid.matrix for value in row_values]
                mv_values = [value for row_values in mv_grid.matrix for value in row_values]
                feature_records.append(
                    {
                        "plate_id": plate_id,
                        "dB_shape": [len(db_grid.matrix), len(db_grid.matrix[0])] if db_grid.matrix else [0, 0],
                        "mV_shape": [len(mv_grid.matrix), len(mv_grid.matrix[0])] if mv_grid.matrix else [0, 0],
                        "dB_min": min(db_values) if db_values else None,
                        "dB_max": max(db_values) if db_values else None,
                        "mV_min": min(mv_values) if mv_values else None,
                        "mV_max": max(mv_values) if mv_values else None,
                        "dB_mean": sum(db_values) / len(db_values) if db_values else None,
                        "mV_mean": sum(mv_values) / len(mv_values) if mv_values else None,
                    }
                )
        output_path = output_dir / "plate_features.json"
        output_path.write_text(json.dumps(feature_records, indent=2), encoding="utf-8")
        return StageResult(
            name=self.name,
            description=self.description,
            success=True,
            output_path=output_path,
            metadata={"records": len(feature_records)},
        )


class ProcessingPipeline:
    def __init__(self, data_root: Path, output_dir: Path):
        self.data_root = data_root
        self.output_dir = output_dir
        self.stages: list[ProcessingStage] = [
            DatasetInventoryStage(),
            DataValidationStage(),
            PlateMetadataExtractionStage(),
            TrainingPreparationStage(),
            FeatureExtractionStage(),
        ]

    def run(self) -> list[StageResult]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        results: list[StageResult] = []
        for stage in self.stages:
            results.append(stage.run(self.data_root, self.output_dir))
        return results


def run_data_pipeline(data_root: Path, output_dir: Path) -> list[StageResult]:
    return ProcessingPipeline(data_root, output_dir).run()
