"""Dataset discovery and validation for plate-wise inspection assets."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional runtime dependency
    Image = None  # type: ignore[assignment]


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
CSV_SUFFIXES = {".csv"}
PLY_SUFFIXES = {".ply", ".obj"}
EXCLUDED_DIRS = {
    ".git",
    "__pycache__",
    "venv",
    ".venv",
    "site-packages",
    "node_modules",
    "outputs",
    "dist",
    "build",
    "tests",
}


def normalize_plate_id(value: str) -> str:
    if not value:
        return ""
    stem = Path(value).stem
    stem = re.split(r"(?i)_[0-9]+kHz", stem, maxsplit=1)[0]
    stem = re.sub(r"(?i)[\s_.-]+\d+(?:\.\d+)?\s*mm$", "", stem)
    stem = re.sub(r"[^A-Z0-9]", "", stem.upper())
    return stem


def discover_dataset_roots(repo_root: Path | None = None) -> list[Path]:
    root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
    discovered: list[Path] = []
    for candidate in (root / "data", root / "DRAIT PLY DATA"):
        if candidate.exists() and candidate.is_dir():
            discovered.append(candidate)
    return discovered


@dataclass
class PlateIssue:
    level: str
    code: str
    plate_id: str
    file_path: str | None = None
    message: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "code": self.code,
            "plate_id": self.plate_id,
            "file_path": self.file_path,
            "message": self.message,
        }


@dataclass
class PlateRecord:
    plate_id: str
    csv_files: list[str] = field(default_factory=list)
    ply_files: list[str] = field(default_factory=list)
    surface_image_paths: list[str] = field(default_factory=list)
    cscan_reference_paths: list[str] = field(default_factory=list)
    material_type: dict[str, Any] | None = None
    thickness_mm: dict[str, Any] | None = None
    damage_area: dict[str, Any] | None = None
    damage_location: dict[str, Any] | None = None
    csv_schema_id: str | None = None
    validation_status: str = "unknown"
    validation_issues: list[str] = field(default_factory=list)

    def to_manifest_entry(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "plate_id": self.plate_id,
            "csv_files": self.csv_files,
            "ply_files": self.ply_files,
            "surface_image_paths": self.surface_image_paths,
            "cscan_reference_paths": self.cscan_reference_paths,
            "csv_schema_id": self.csv_schema_id,
            "validation_status": self.validation_status,
            "validation_issues": self.validation_issues,
        }
        if self.material_type is not None:
            entry["material_type"] = self.material_type
        if self.thickness_mm is not None:
            entry["thickness_mm"] = self.thickness_mm
        if self.damage_area is not None:
            entry["damage_area"] = self.damage_area
        if self.damage_location is not None:
            entry["damage_location"] = self.damage_location
        return entry


def _path_relative(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.as_posix()


def _metadata_value(value: Any, *, source: str, value_type: str) -> dict[str, Any]:
    if value is None:
        return {"value": None, "source": source, "type": value_type, "known": False}
    return {"value": value, "source": source, "type": value_type, "known": True}


def _extract_material_hint(plate_id: str) -> str | None:
    lower = plate_id.lower()
    if any(token in lower for token in ("nc", "wpm", "ypm")):
        return "CFRP"
    if "gfrp" in lower or "glass" in lower:
        return "GFRP"
    if "al" in lower or "aluminum" in lower:
        return "aluminum"
    return None


def _extract_thickness_hint(path: Path, plate_id: str) -> float | None:
    combined = f"{path.name} {plate_id}"
    for match in re.finditer(r"(?i)(\d+(?:\.\d+)?)\s*mm", combined):
        try:
            return float(match.group(1))
        except ValueError:
            continue
    return None


def _extract_damage_hint(path: Path, plate_id: str) -> str | None:
    lower = f"{path.name} {plate_id}".lower()
    if any(token in lower for token in ("hole", "damage", "dent", "defect", "limited")):
        return "localized_defect"
    if "notch" in lower:
        return "notch"
    if "delam" in lower:
        return "delamination"
    return None


def _extract_damage_location_hint(path: Path, plate_id: str) -> str | None:
    combined = f"{path.name} {plate_id}".lower()
    for token, value in {
        "center": "center",
        "mid": "center",
        "top_left": "top_left",
        "top-left": "top_left",
        "tl": "top_left",
        "top_right": "top_right",
        "top-right": "top_right",
        "tr": "top_right",
        "bottom_left": "bottom_left",
        "bottom-left": "bottom_left",
        "bl": "bottom_left",
        "bottom_right": "bottom_right",
        "bottom-right": "bottom_right",
        "br": "bottom_right",
    }.items():
        if token in combined:
            return value
    return None


def _is_ignored_path(path: Path) -> bool:
    return any(part in EXCLUDED_DIRS for part in path.parts)


def _group_files(dataset_roots: Iterable[Path]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for root in dataset_roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or _is_ignored_path(path):
                continue
            if "processed" in path.parts:
                continue
            lower_name = path.name.lower()
            if path.suffix.lower() not in {*IMAGE_SUFFIXES, *CSV_SUFFIXES, *PLY_SUFFIXES}:
                continue
            plate_id = normalize_plate_id(path.name)
            if not plate_id:
                candidate_parent = normalize_plate_id(path.parent.name)
                if candidate_parent:
                    plate_id = candidate_parent
                else:
                    continue
            entry = records.setdefault(
                plate_id,
                {
                    "plate_id": plate_id,
                    "csv_files": [],
                    "ply_files": [],
                    "surface_image_paths": [],
                    "cscan_reference_paths": [],
                },
            )
            if path.suffix.lower() in CSV_SUFFIXES:
                entry["csv_files"].append(path.as_posix())
                if "db" in lower_name or "dB" in lower_name or lower_name.endswith("_db.png"):
                    entry["cscan_reference_paths"].append(path.as_posix())
            elif path.suffix.lower() in PLY_SUFFIXES:
                entry["ply_files"].append(path.as_posix())
            elif path.suffix.lower() in IMAGE_SUFFIXES:
                if "db" in lower_name or "mv" in lower_name or lower_name.endswith("_db.png"):
                    entry["cscan_reference_paths"].append(path.as_posix())
                elif "db" not in lower_name and "mv" not in lower_name:
                    entry["surface_image_paths"].append(path.as_posix())
    return records


def _infer_record_metadata(plate_id: str, paths: Iterable[str]) -> dict[str, dict[str, Any]]:
    candidate_paths = list(paths)
    source_path = Path(candidate_paths[0]) if candidate_paths else Path(plate_id)
    metadata: dict[str, dict[str, Any]] = {}
    material = _extract_material_hint(plate_id)
    thickness = _extract_thickness_hint(source_path, plate_id)
    damage = _extract_damage_hint(source_path, plate_id)
    location = _extract_damage_location_hint(source_path, plate_id)
    if material is not None:
        metadata["material_type"] = _metadata_value(material, source="plate_id", value_type="string")
    if thickness is not None:
        metadata["thickness_mm"] = _metadata_value(thickness, source="plate_id_or_path", value_type="float")
    if damage is not None:
        metadata["damage_area"] = _metadata_value(damage, source="plate_id_or_path", value_type="string")
    if location is not None:
        metadata["damage_location"] = _metadata_value(location, source="plate_id_or_path", value_type="string")
    return metadata


def inspect_csv_schema(path: Path) -> dict[str, Any]:
    rows: list[list[str]] = []
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle)
            for index, row in enumerate(reader):
                rows.append(row)
                if index >= 200:
                    break
    except OSError as error:
        return {"error": str(error), "path": str(path), "valid": False}
    if not rows:
        return {"path": str(path), "valid": False, "error": "empty csv"}
    header = rows[0]
    data_rows = rows[1:]
    row_count = len(data_rows)
    column_count = max(len(row) for row in rows)
    sanitized_rows = [[(cell.strip() if isinstance(cell, str) else str(cell)).strip() for cell in row] for row in data_rows]
    missing_values = sum(1 for row in sanitized_rows for value in row if value in {"", "nan", "na", "n/a", "null"})
    duplicate_rows = len(sanitized_rows) - len({tuple(row) for row in sanitized_rows})
    numeric_columns: list[dict[str, Any]] = []
    numeric_ranges: dict[str, dict[str, float | None]] = {}
    coordinate_columns: list[str] = []
    measurement_columns: list[str] = []
    for index, header_name in enumerate(header):
        values = [row[index] if index < len(row) else "" for row in sanitized_rows]
        non_empty = [value for value in values if value not in {"", "nan", "na", "n/a", "null"}]
        try:
            numbers = [float(value) for value in non_empty]
        except ValueError:
            numbers = []
        if len(numbers) == len(non_empty) and non_empty:
            numeric_columns.append({
                "index": index,
                "name": header_name,
                "count": len(numbers),
                "min": min(numbers),
                "max": max(numbers),
            })
            numeric_ranges[header_name] = {"min": min(numbers), "max": max(numbers)}
        candidate_name = header_name.lower()
        if re.search(r"(x|y).*mm|mm.*(x|y)|coord", candidate_name) or candidate_name in {"x", "y", "x_mm", "y_mm"}:
            coordinate_columns.append(header_name)
        elif not any(token in candidate_name for token in ("id", "plate", "file", "label")):
            measurement_columns.append(header_name)
    schema_id = hashlib.sha1(
        json.dumps(header, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    return {
        "path": str(path),
        "valid": True,
        "schema_id": schema_id,
        "column_names": header,
        "row_count": row_count,
        "column_count": column_count,
        "missing_value_count": missing_values,
        "duplicate_row_count": duplicate_rows,
        "numeric_columns": numeric_columns,
        "coordinate_columns": coordinate_columns,
        "measurement_columns": measurement_columns,
        "numeric_ranges": numeric_ranges,
        "sample_rows": data_rows[:3],
    }


def inspect_ply(path: Path) -> dict[str, Any]:
    try:
        data = path.read_bytes()
    except OSError as error:
        return {"path": str(path), "valid": False, "error": str(error)}
    marker = data.find(b"end_header")
    if marker < 0:
        return {"path": str(path), "valid": False, "error": "missing end_header"}
    header_end = marker + len(b"end_header")
    if data[header_end : header_end + 2] == b"\r\n":
        body_start = header_end + 2
    elif data[header_end : header_end + 1] in (b"\r", b"\n"):
        body_start = header_end + 1
    else:
        body_start = header_end
    try:
        header = data[:header_end].decode("ascii")
    except UnicodeDecodeError:
        return {"path": str(path), "valid": False, "error": "non-ascii ply header"}
    lines = [line.strip().split() for line in header.splitlines()]
    format_line = next((line for line in lines if line and line[0] == "format"), None)
    format_name = format_line[1] if format_line and len(format_line) > 1 else "unknown"
    elements = []
    vertex_properties: list[str] = []
    face_count = 0
    vertex_count = 0
    texture_file = None
    for line in lines:
        if not line:
            continue
        if line[0] == "comment" and len(line) >= 3 and line[1].lower() == "texturefile":
            texture_file = " ".join(line[2:])
        elif line[0] == "element":
            if len(line) >= 3:
                name = line[1]
                count = int(line[2])
                elements.append({"name": name, "count": count})
                if name == "vertex":
                    vertex_count = count
                elif name == "face":
                    face_count = count
        elif line[0] == "property" and len(line) >= 3:
            prop_name = line[-1]
            if elements and elements[-1]["name"] == "vertex":
                vertex_properties.append(prop_name)
    coordinate_ranges: dict[str, dict[str, float]] = {}
    xyz_present = {"x", "y", "z"}.issubset(set(vertex_properties))
    if xyz_present:
        try:
            import numpy as np

            dtype_fields = []
            for name in vertex_properties:
                dtype_fields.append((name, "<f4"))
            dtype = np.dtype(dtype_fields)
            vertex_bytes = vertex_count * dtype.itemsize
            vertex_data = data[body_start : body_start + vertex_bytes]
            if len(vertex_data) == vertex_bytes:
                vertices = np.frombuffer(vertex_data, dtype=dtype, count=vertex_count)
                for axis in ("x", "y", "z"):
                    if axis in vertices.dtype.names:
                        values = vertices[axis].astype(np.float64)
                        coordinate_ranges[axis] = {"min": float(np.min(values)), "max": float(np.max(values))}
        except Exception:
            coordinate_ranges = {}
    kind = "surface_mesh" if face_count > 0 else "point_cloud" if vertex_count > 0 else "unknown"
    return {
        "path": str(path),
        "valid": True,
        "format": format_name,
        "vertex_count": vertex_count,
        "face_count": face_count,
        "vertex_properties": vertex_properties,
        "has_xyz": xyz_present,
        "coordinate_ranges": coordinate_ranges,
        "texture_file": texture_file,
        "structure_kind": kind,
    }


def inspect_surface_image(path: Path) -> dict[str, Any]:
    if Image is None:
        return {"path": str(path), "valid": False, "error": "Pillow not installed"}
    try:
        with Image.open(path) as image:
            width, height = image.size
            mode = image.mode
            file_format = image.format
            image.verify()
        return {
            "path": str(path),
            "valid": True,
            "width": width,
            "height": height,
            "mode": mode,
            "format": file_format,
            "file_size_bytes": path.stat().st_size,
        }
    except Exception as error:  # pragma: no cover - image-specific validation path
        return {"path": str(path), "valid": False, "error": str(error)}


def validate_plate_record(plate_id: str, *, csv_files: list[str], ply_files: list[str], surface_image_paths: list[str], cscan_reference_paths: list[str]) -> tuple[list[str], list[str]]:
    warnings: list[str] = []
    errors: list[str] = []
    if not csv_files:
        warnings.append("plate has no CSV files")
    seen_csv_types: set[str] = set()
    for csv_path in csv_files:
        if not Path(csv_path).is_file():
            errors.append(f"missing CSV file: {csv_path}")
            continue
        lower_name = Path(csv_path).name.lower()
        if "db" in lower_name:
            seen_csv_types.add("dB")
        elif "mv" in lower_name:
            seen_csv_types.add("mV")
    if "dB" in seen_csv_types and "mV" not in seen_csv_types:
        warnings.append("plate has a dB scan but no matching mV scan")
    if "mV" in seen_csv_types and "dB" not in seen_csv_types:
        warnings.append("plate has an mV scan but no matching dB scan")
    if not surface_image_paths:
        warnings.append("plate has no verified surface image association")
    if not ply_files:
        warnings.append("plate has no associated PLY file")
    if len(csv_files) > 2:
        warnings.append("plate has multiple CSV candidates; manual review may be required")
    if not cscan_reference_paths:
        warnings.append("plate has no C-scan reference image for quick visual comparison")
    return warnings, errors


def build_plate_manifest(
    data_root: Path | str,
    *,
    output_path: Path | str | None = None,
    dataset_roots: list[Path] | None = None,
) -> dict[str, Any]:
    root = Path(data_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"dataset root does not exist: {root}")
    roots = list(dataset_roots) if dataset_roots is not None else discover_dataset_roots(root.parent)
    if not roots:
        roots = [root]
    grouped = _group_files(roots)
    plates: list[dict[str, Any]] = []
    error_count = 0
    warning_count = 0
    for plate_id in sorted(grouped):
        entry = grouped[plate_id]
        csv_files = sorted(entry["csv_files"])
        ply_files = sorted(entry["ply_files"])
        surface = sorted(entry["surface_image_paths"])
        cscan = sorted(entry["cscan_reference_paths"])
        warnings, errors = validate_plate_record(
            plate_id,
            csv_files=csv_files,
            ply_files=ply_files,
            surface_image_paths=surface,
            cscan_reference_paths=cscan,
        )
        metadata = _infer_record_metadata(plate_id, csv_files or surface or ply_files)
        csv_summaries = [inspect_csv_schema(Path(path)) for path in csv_files[:8]]
        ply_summaries = [inspect_ply(Path(path)) for path in ply_files[:8]]
        image_summaries = [inspect_surface_image(Path(path)) for path in surface[:8]]
        record = PlateRecord(
            plate_id=plate_id,
            csv_files=csv_files,
            ply_files=ply_files,
            surface_image_paths=surface,
            cscan_reference_paths=cscan,
            material_type=metadata.get("material_type"),
            thickness_mm=metadata.get("thickness_mm"),
            damage_area=metadata.get("damage_area"),
            damage_location=metadata.get("damage_location"),
            csv_schema_id=(csv_summaries[0].get("schema_id") if csv_summaries else None),
            validation_status="warning" if warnings else "valid",
            validation_issues=warnings + errors,
        )
        if errors:
            record.validation_status = "error"
        if warnings:
            warning_count += len(warnings)
        error_count += len(errors)
        manifest_entry = record.to_manifest_entry()
        manifest_entry["csv_summaries"] = csv_summaries
        manifest_entry["ply_summaries"] = ply_summaries
        manifest_entry["surface_image_summaries"] = image_summaries
        manifest_entry["validation_warnings"] = warnings
        manifest_entry["validation_errors"] = errors
        plates.append(manifest_entry)

    manifest = {
        "dataset_root": root.as_posix(),
        "plate_count": len(plates),
        "plates": plates,
        "summary": {
            "warning_count": warning_count,
            "error_count": error_count,
            "plates_with_pair": sum(
                1
                for plate in plates
                if any("dB" in Path(csv).name.lower() for csv in plate["csv_files"])
                and any("mv" in Path(csv).name.lower() for csv in plate["csv_files"])
            ),
            "plates_with_surface_image": sum(1 for plate in plates if plate["surface_image_paths"]),
            "plates_with_ply": sum(1 for plate in plates if plate["ply_files"]),
        },
    }
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def generate_quality_report(manifest: dict[str, Any]) -> dict[str, Any]:
    plates = manifest.get("plates", [])
    report = {
        "plate_count": manifest.get("plate_count", 0),
        "status": "ok" if not any(plate.get("validation_status") == "error" for plate in plates) else "issues_detected",
        "warning_count": sum(len(plate.get("validation_warnings", [])) for plate in plates),
        "error_count": sum(len(plate.get("validation_errors", [])) for plate in plates),
        "plates_without_csv_pair": sum(
            1
            for plate in plates
            if not any("dB" in Path(path).name.lower() for path in plate.get("csv_files", []))
            or not any("mv" in Path(path).name.lower() for path in plate.get("csv_files", []))
        ),
        "plates_with_missing_surface_image": sum(1 for plate in plates if not plate.get("surface_image_paths")),
        "plates_with_no_ply": sum(1 for plate in plates if not plate.get("ply_files")),
    }
    return report
