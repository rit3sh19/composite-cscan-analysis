"""Build a portable plate-level manifest for the retained composite dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.dataset_analysis import build_plate_manifest, generate_quality_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data") / "plate_manifest.json")
    args = parser.parse_args()
    manifest = build_plate_manifest(args.data_root, output_path=args.output)
    quality = generate_quality_report(manifest)
    print(json.dumps({"manifest": str(args.output), "quality_report": quality}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
