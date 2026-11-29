"""Build a curated preprocessing-ready manifest from validated paired-plate records."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_preprocessing_manifest(
    manifest_path: Path | str,
    *,
    output_path: Path | str | None = None,
    subset_dir: Path | str | None = None,
) -> dict[str, Any]:
    source = Path(manifest_path)
    if not source.exists():
        raise FileNotFoundError(f"training manifest does not exist: {source}")

    rows = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"training manifest is not a list: {source}")

    valid_rows: list[dict[str, Any]] = []
    for row in rows:
        plate_id = str(row.get("plate_id") or "").strip()
        dB_csv = str(row.get("dB_csv") or "").strip()
        mV_csv = str(row.get("mV_csv") or "").strip()
        shape = row.get("shape") or []
        if not plate_id or not dB_csv or not mV_csv:
            continue
        if not isinstance(shape, list) or len(shape) != 2:
            continue
        try:
            shape_tuple = (int(shape[0]), int(shape[1]))
        except (TypeError, ValueError):
            continue
        valid_rows.append(
            {
                "plate_id": plate_id,
                "dB_csv": dB_csv,
                "mV_csv": mV_csv,
                "surface_image": row.get("surface_image") or "",
                "material_hint": row.get("material_hint") or "unknown",
                "shape": list(shape_tuple),
                "dB_mean": row.get("dB_mean"),
                "dB_std": row.get("dB_std"),
                "mV_mean": row.get("mV_mean"),
                "mV_std": row.get("mV_std"),
            }
        )

    valid_rows.sort(key=lambda item: item["plate_id"])
    by_shape: dict[str, list[str]] = defaultdict(list)
    by_material: dict[str, list[str]] = defaultdict(list)
    for item in valid_rows:
        shape_key = f"{item['shape'][0]}x{item['shape'][1]}"
        by_shape[shape_key].append(item["plate_id"])
        by_material[str(item["material_hint"])].append(item["plate_id"])

    manifest = {
        "source_manifest": str(source),
        "total_valid_pairs": len(valid_rows),
        "plate_ids": [item["plate_id"] for item in valid_rows],
        "plates_by_shape": dict(sorted(by_shape.items())),
        "plates_by_material_hint": dict(sorted(by_material.items())),
        "plates": valid_rows,
    }

    if subset_dir is not None:
        target_dir = Path(subset_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        copied: list[str] = []
        for item in valid_rows:
            for key in ("dB_csv", "mV_csv"):
                source_file = ROOT / item[key]
                if not source_file.exists():
                    continue
                destination = target_dir / source_file.name
                if destination.exists():
                    destination.unlink()
                shutil.copy2(source_file, destination)
                copied.append(str(destination))
        manifest["subset_directory"] = str(target_dir)
        manifest["copied_files"] = copied

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs") / "stage_run" / "training_manifest.json",
        help="Path to the validated training manifest produced by the data pipeline.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs") / "stage_run" / "preprocessing_manifest.json",
    )
    parser.add_argument(
        "--subset-dir",
        type=Path,
        default=Path("outputs") / "stage_run" / "preprocessing_subset",
        help="Optional directory to copy selected dB/mV CSV pairs for a training-ready subset.",
    )
    args = parser.parse_args()

    manifest = build_preprocessing_manifest(args.input, output_path=args.output, subset_dir=args.subset_dir)
    print(
        json.dumps(
            {
                "source_manifest": manifest["source_manifest"],
                "total_valid_pairs": manifest["total_valid_pairs"],
                "shape_counts": {k: len(v) for k, v in manifest["plates_by_shape"].items()},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
