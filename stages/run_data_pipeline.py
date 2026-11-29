"""Command-line runner for the offline plate-data processing pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stages.data_pipeline import run_data_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "stages")
    args = parser.parse_args()
    results = run_data_pipeline(args.data_root, args.output_dir)
    print(json.dumps([{"name": result.name, "success": result.success, "output": str(result.output_path), "metadata": result.metadata} for result in results], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
