"""Generate a unique compatibility HQGAN inspection CSV from user inputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.hqgan_adapter import generate_with_hqgan
from app.validation import GenerationRequest


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface-image", type=Path, required=True)
    parser.add_argument("--material", required=True)
    parser.add_argument("--thickness-mm", type=float, required=True)
    parser.add_argument("--damage-width-mm", type=float, default=20.0)
    parser.add_argument("--damage-height-mm", type=float, default=15.0)
    parser.add_argument("--damage-location", choices=("center", "top_left", "top_right", "bottom_left", "bottom_right"), default="center")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "generated_csv")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "hqgan_compatibility.pt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    request = GenerationRequest(
        surface_image=args.surface_image,
        material=args.material,
        thickness_mm=args.thickness_mm,
        damage_width_mm=args.damage_width_mm,
        damage_height_mm=args.damage_height_mm,
        damage_location=args.damage_location,
        seed=args.seed,
    )
    result = generate_with_hqgan(
        checkpoint=args.checkpoint,
        request=request,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
