"""Build a reviewable candidate mapping table without guessing plate identities."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from app.preprocessing.csv_processor import (
    NativeMeasurementGrid,
    normalize_plate_id,
    parse_native_csv,
)
from app.preprocessing.image_processor import IMAGE_SUFFIXES


@dataclass
class PlateMapping:
    plate_id: str
    surface_images: list[str] = field(default_factory=list)
    dB_csv_candidates: list[str] = field(default_factory=list)
    mV_csv_candidates: list[str] = field(default_factory=list)
    ply_files: list[str] = field(default_factory=list)
    cscan_reference_candidates: list[str] = field(default_factory=list)
    duplicate_pairs: list[str] = field(default_factory=list)
    status: str = "candidate"
    issues: list[str] = field(default_factory=list)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_plate_mapping(data_roots: Iterable[Path]) -> list[PlateMapping]:
    records: dict[str, PlateMapping] = {}

    def record(plate_id: str) -> PlateMapping:
        return records.setdefault(plate_id, PlateMapping(plate_id=plate_id))

    for root in data_roots:
        root = Path(root)
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "processed" in path.parts:
                continue
            relative = path.as_posix()
            suffix = path.suffix.lower()
            plate_id = normalize_plate_id(path)
            if not plate_id:
                continue

            if suffix == ".csv" and (".db(" in path.name.lower() or ".mv(" in path.name.lower()):
                entry = record(plate_id)
                try:
                    grid = parse_native_csv(path)
                except (ValueError, OSError) as error:
                    entry.status = "invalid"
                    entry.issues.append(f"{path}: {error}")
                    continue
                target = entry.dB_csv_candidates if grid.channel == "dB" else entry.mV_csv_candidates
                if relative not in target:
                    target.append(relative)
            elif suffix in {".ply", ".obj"}:
                record(plate_id).ply_files.append(relative)
            elif suffix in IMAGE_SUFFIXES:
                lower = path.name.lower()
                entry = record(plate_id)
                if "_db." in lower or "_db_" in lower or ".db(" in lower:
                    entry.cscan_reference_candidates.append(relative)
                else:
                    entry.surface_images.append(relative)

    for plate_id, entry in records.items():
        if not entry.dB_csv_candidates or not entry.mV_csv_candidates:
            entry.status = "incomplete"
            if not entry.dB_csv_candidates:
                entry.issues.append("missing dB CSV")
            if not entry.mV_csv_candidates:
                entry.issues.append("missing mV CSV")
            continue

        db_grids: dict[str, NativeMeasurementGrid] = {}
        mv_grids: dict[str, NativeMeasurementGrid] = {}
        for path_text in entry.dB_csv_candidates:
            grid = parse_native_csv(Path(path_text))
            db_grids.setdefault(grid.sha256, grid)
        for path_text in entry.mV_csv_candidates:
            grid = parse_native_csv(Path(path_text))
            mv_grids.setdefault(grid.sha256, grid)

        if len(db_grids) == 1 and len(mv_grids) == 1:
            entry.status = "candidate_pair"
            db = next(iter(db_grids.values()))
            mv = next(iter(mv_grids.values()))
            if db.values.shape != mv.values.shape:
                entry.status = "mismatch"
                entry.issues.append(
                    f"dB/mV shape mismatch: {db.values.shape} != {mv.values.shape}"
                )
            if not (db.xs_mm.shape == mv.xs_mm.shape and (db.xs_mm == mv.xs_mm).all()):
                entry.status = "mismatch"
                entry.issues.append("dB/mV X coordinates differ")
            if not (db.ys_mm.shape == mv.ys_mm.shape and (db.ys_mm == mv.ys_mm).all()):
                entry.status = "mismatch"
                entry.issues.append("dB/mV Y coordinates differ")
        else:
            entry.status = "ambiguous"
            entry.issues.append("multiple distinct dB/mV copies require physical-plate confirmation")

        duplicate_count = len(entry.dB_csv_candidates) + len(entry.mV_csv_candidates)
        unique_count = len(db_grids) + len(mv_grids)
        if duplicate_count > unique_count:
            entry.duplicate_pairs.append(
                f"{duplicate_count - unique_count} duplicate dB/mV file copies detected"
            )

    return sorted(records.values(), key=lambda item: item.plate_id)


def write_mapping_table(mapping: list[PlateMapping], output_dir: Path) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "plate_mapping.csv"
    json_path = output_dir / "plate_mapping.json"

    fieldnames = (
        "plate_id",
        "status",
        "surface_images",
        "dB_csv_candidates",
        "mV_csv_candidates",
        "ply_files",
        "cscan_reference_candidates",
        "duplicate_pairs",
        "issues",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for entry in mapping:
            row = asdict(entry)
            for key in fieldnames:
                if isinstance(row[key], list):
                    row[key] = " | ".join(row[key])
            writer.writerow(row)
    json_path.write_text(
        json.dumps([asdict(entry) for entry in mapping], indent=2),
        encoding="utf-8",
    )
    return {"csv": csv_path, "json": json_path}
