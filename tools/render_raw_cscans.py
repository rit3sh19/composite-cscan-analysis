"""Render raw paired ultrasonic CSV grids as measurement-style C-scan images."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from app.cscan import load_measurement_csv, write_heatmap


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--plate", required=True, help="Plate ID, for example V1214NC19")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    matches = sorted(
        path
        for path in args.input_dir.glob(f"{args.plate}_140kHz*.csv")
        if ".mV(" in path.name or ".dB(" in path.name
    )
    if not matches:
        raise SystemExit(f"no paired measurement CSVs found for {args.plate}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in matches:
        channel = "mV" if ".mV(" in path.name else "dB"
        output = args.output_dir / f"{args.plate}_{channel}_cscan.png"
        info = write_heatmap(load_measurement_csv(path), output)
        print(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
