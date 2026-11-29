"""Build a non-destructive index of retained raw inspection assets."""

from __future__ import annotations

import csv
import re
from pathlib import Path


def normalize_plate_id(value: str) -> str:
    stem = Path(value).stem
    stem = re.split(r"(?i)_[0-9]+kHz", stem, maxsplit=1)[0]
    stem = re.sub(r"(?i)[\s_.-]+\d+(?:\.\d+)?\s*mm$", "", stem)
    stem = re.sub(r"[^A-Z0-9]", "", stem.upper())
    return stem


def build_asset_index(root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for source_root in (root / "data", root / "DRAIT PLY DATA"):
        if not source_root.exists():
            continue
        for path in sorted(source_root.rglob("*")):
            if not path.is_file() or "processed" in path.parts:
                continue
            rows.append(
                {
                    "relative_path": path.relative_to(root).as_posix(),
                    "suffix": path.suffix.lower(),
                    "bytes": path.stat().st_size,
                }
            )
    return rows


def build_plate_inventory(data_root: Path) -> list[dict[str, object]]:
    by_plate: dict[str, dict[str, object]] = {}
    for path in sorted(data_root.rglob("*")):
        if not path.is_file():
            continue
        if "processed" in path.parts:
            continue
        plate_id = normalize_plate_id(path.name)
        if not plate_id:
            continue
        entry = by_plate.setdefault(
            plate_id,
            {
                "plate_id": plate_id,
                "surface_image": "",
                "dB_csv": "",
                "mV_csv": "",
                "ply_files": [],
                "cscan_image": "",
            },
        )
        lower_name = path.name.lower()
        if path.suffix.lower() in {".obj", ".ply"}:
            entry["ply_files"].append(path.relative_to(data_root.parent).as_posix())
        if path.suffix.lower() == ".csv":
            if "db" in lower_name:
                entry["dB_csv"] = path.relative_to(data_root.parent).as_posix()
            elif "mv" in lower_name:
                entry["mV_csv"] = path.relative_to(data_root.parent).as_posix()
        elif path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            if lower_name.endswith("_db.png") or "_db." in lower_name or "_dB." in lower_name:
                entry["cscan_image"] = path.relative_to(data_root.parent).as_posix()
            elif "db" not in lower_name and "mv" not in lower_name:
                if not entry["surface_image"]:
                    entry["surface_image"] = path.relative_to(data_root.parent).as_posix()
    plates = []
    for entry in sorted(by_plate.values(), key=lambda item: str(item["plate_id"])):
        if not entry["surface_image"] and entry["dB_csv"] and entry["mV_csv"]:
            entry["surface_image"] = ""
        plates.append(
            {
                "plate_id": entry["plate_id"],
                "surface_image": entry["surface_image"],
                "dB_csv": entry["dB_csv"],
                "mV_csv": entry["mV_csv"],
                "ply_files": entry["ply_files"],
                "cscan_image": entry["cscan_image"],
            }
        )
    return plates


def main() -> int:
    root = Path(__file__).parents[1]
    asset_output = root / "data" / "dataset_index.csv"
    inventory_output = root / "data" / "plate_inventory.csv"
    asset_rows = build_asset_index(root)
    with asset_output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=("relative_path", "suffix", "bytes"))
        writer.writeheader()
        writer.writerows(asset_rows)
    plate_rows = build_plate_inventory(root / "data")
    with inventory_output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=("plate_id", "surface_image", "dB_csv", "mV_csv", "ply_files", "cscan_image"),
        )
        writer.writeheader()
        for row in plate_rows:
            writer.writerow(
                {
                    "plate_id": row["plate_id"],
                    "surface_image": row["surface_image"],
                    "dB_csv": row["dB_csv"],
                    "mV_csv": row["mV_csv"],
                    "ply_files": "; ".join(row["ply_files"]),
                    "cscan_image": row["cscan_image"],
                }
            )
    print(f"indexed {len(asset_rows)} retained raw assets: {asset_output}")
    print(f"indexed {len(plate_rows)} plate records: {inventory_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
