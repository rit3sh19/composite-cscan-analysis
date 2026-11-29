"""Render a C-scan PNG from the generated inspection CSV format."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.cscan import generate_cscan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="path to the generated CSV")
    parser.add_argument("--output", type=Path, required=True, help="output PNG path")
    parser.add_argument("--channel", choices=("dB", "mV", "signal"), default=None, help="Select a channel to render")
    args = parser.parse_args()
    result = generate_cscan(args.csv, args.output, channel=args.channel)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
