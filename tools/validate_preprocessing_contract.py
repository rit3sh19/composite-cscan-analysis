"""Validate that a manifest conforms to the preprocessing normalization contract."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def normalize_plate_id(value: str) -> str:
    stem = Path(value).stem
    stem = stem.replace("_140kHz", "")
    stem = stem.replace("_500kHz", "")
    stem = stem.replace("_140KHz", "")
    stem = stem.replace("_500KHz", "")
    stem = stem.replace("_0.72MM", "")
    stem = stem.replace("_0.72mm", "")
    stem = stem.replace("-0.72MM", "")
    import re

    stem = re.split(r"(?i)_[0-9]+kHz", stem, maxsplit=1)[0]
    stem = re.sub(r"(?i)[\s_.-]+\d+(?:\.\d+)?\s*mm$", "", stem)
    stem = re.sub(r"[^A-Z0-9]", "", stem.upper())
    return stem


def load_csv_matrix(path: Path) -> tuple[list[list[float]], tuple[int, int]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if not rows or len(rows) < 2:
        raise ValueError(f"empty or header-only CSV: {path}")
    if len(rows[0]) < 2:
        raise ValueError(f"missing leading coordinate column: {path}")
    data_rows = rows[1:]
    width = len(rows[0]) - 1
    if any(len(row) != width + 1 for row in data_rows):
        raise ValueError(f"non-rectangular CSV matrix: {path}")
    values: list[list[float]] = []
    for row in data_rows:
        parsed: list[float] = []
        for cell in row[1:]:
            if cell.strip() in {"", "nan", "NaN", "na", "N/A", "null", "NULL"}:
                raise ValueError(f"missing numeric value in {path}")
            try:
                value = float(cell)
            except ValueError as error:
                raise ValueError(f"non-numeric cell in {path}: {cell!r}") from error
            if not math.isfinite(value):
                raise ValueError(f"non-finite value in {path}: {value}")
            parsed.append(value)
        values.append(parsed)
    if not values or not values[0]:
        raise ValueError(f"no numeric rows for {path}")
    return values, (len(values), len(values[0]))


def validate_contract(manifest_path: Path, contract_path: Path) -> dict[str, object]:
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("plates") if isinstance(manifest, dict) else manifest
    if not isinstance(entries, list):
        raise ValueError(f"manifest does not contain a list of plates: {manifest_path}")

    rule_set = contract["rules"]
    allowed_shapes = {
        tuple(item)
        for item in rule_set["shape_policy"]["allowed_shapes"]
    }
    violations: list[str] = []
    valid_pairs = 0
    checked = 0
    for entry in entries:
        plate_id = str(entry.get("plate_id") or "").strip()
        if not plate_id:
            violations.append("missing plate_id")
            continue
        db_csv = str(entry.get("dB_csv") or "").strip()
        mv_csv = str(entry.get("mV_csv") or "").strip()
        if not db_csv or not mv_csv:
            violations.append(f"{plate_id}: missing dB or mV CSV pair")
            continue

        db_path = (ROOT / db_csv).resolve()
        mv_path = (ROOT / mv_csv).resolve()
        checked += 1
        entry_violations: list[str] = []

        if not db_path.exists() or not mv_path.exists():
            entry_violations.append(f"referenced CSV file not found")
        else:
            try:
                db_values, db_shape = load_csv_matrix(db_path)
                mv_values, mv_shape = load_csv_matrix(mv_path)
            except ValueError as exc:
                entry_violations.append(str(exc))
            else:
                if db_shape != mv_shape:
                    entry_violations.append(f"shape mismatch {db_shape} != {mv_shape}")
                if rule_set["shape_policy"]["require_shape_in_allowed_set_for_training_set"] and db_shape not in allowed_shapes:
                    entry_violations.append(f"shape {db_shape} is not in the allowed training set")
                if not db_values or not mv_values:
                    entry_violations.append("empty grids")

        if entry_violations:
            violations.append(f"{plate_id}: {'; '.join(entry_violations)}")
        else:
            valid_pairs += 1

    result = {
        "contract_version": contract["contract_version"],
        "manifest": str(manifest_path),
        "checked_pairs": checked,
        "valid_pairs": valid_pairs,
        "violations": violations,
        "status": "pass" if not violations else "fail",
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Preprocessing manifest JSON to validate.")
    parser.add_argument(
        "--contract",
        type=Path,
        default=ROOT / "configs" / "preprocessing_contract.json",
        help="JSON contract file describing the preprocessing rules.",
    )
    args = parser.parse_args()

    result = validate_contract(args.manifest, args.contract)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
