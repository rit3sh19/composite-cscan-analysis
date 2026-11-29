"""Command-line interface for the conditioned C-scan prototype."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.pipeline import generate
from app.dent_detection import run_dent_detection
from app.visual_anomaly import screen_visual_anomalies
from app.scan_reference import generate_scan_reference
from app.ply_surface import analyze_ply_surface
from app.plate_visualization import export_plate_visualization
from app.validation import GenerationRequest
from app.web import serve


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "generate",
            "serve",
            "detect-dents",
            "screen-dents",
            "scan-reference",
            "analyze-ply",
            "plate-visualization",
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--surface-image", type=Path)
    parser.add_argument("--material")
    parser.add_argument("--thickness-mm", type=float)
    parser.add_argument("--damage-width-mm", type=float)
    parser.add_argument("--damage-height-mm", type=float)
    parser.add_argument(
        "--damage-location",
        choices=("center", "top_left", "top_right", "bottom_left", "bottom_right"),
        default="center",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--model",
        choices=("baseline", "raw_reference", "hqgan"),
        default="raw_reference",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models") / "hqgan_compatibility.pt",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--window-size", type=int, default=96)
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument(
        "--minimum-score",
        type=float,
        help="candidate score cutoff (defaults to 8 for local contrast or 2 for multiscale DoG)",
    )
    parser.add_argument(
        "--screen-method",
        choices=("local_contrast", "multiscale_dog"),
        default="local_contrast",
        help="untrained photo heuristic to use with screen-dents",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--texture",
        type=Path,
        help="optional texture image for a PLY that does not resolve its TextureFile",
    )
    args = parser.parse_args()
    if args.command == "serve":
        serve(args.host, args.port)
        return 0
    if args.command == "plate-visualization":
        if args.source is None:
            parser.error("plate-visualization requires --source with a generated inspection CSV")
        output_path = args.output_dir / "plate_visualization.json"
        result = export_plate_visualization(args.source, output_path, mode="mode_b")
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "detect-dents":
        missing = [
            name for name, value in (("weights", args.weights), ("source", args.source))
            if value is None
        ]
        if missing:
            parser.error(f"detect-dents requires: {', '.join('--' + name for name in missing)}")
        try:
            result = run_dent_detection(
                weights=args.weights,
                source=args.source,
                output_dir=args.output_dir,
                confidence=args.conf,
                image_size=args.imgsz,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "screen-dents":
        if args.source is None:
            parser.error("screen-dents requires --source")
        try:
            result = screen_visual_anomalies(
                source=args.source,
                output_dir=args.output_dir,
                window_size=args.window_size,
                max_candidates=(
                    8 if args.max_candidates is None else args.max_candidates
                ),
                minimum_score=args.minimum_score,
                method=args.screen_method,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "scan-reference":
        if args.source is None:
            parser.error("scan-reference requires --source with a surface image")
        try:
            result = generate_scan_reference(
                surface_image=args.source,
                output_dir=args.output_dir,
                data_root=args.data_root,
                max_candidates=(
                    4 if args.max_candidates is None else args.max_candidates
                ),
            )
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "analyze-ply":
        if args.source is None:
            parser.error("analyze-ply requires --source with a textured PLY mesh")
        try:
            result = analyze_ply_surface(
                ply_path=args.source,
                output_dir=args.output_dir,
                texture_path=args.texture,
                max_candidates=(
                    8 if args.max_candidates is None else args.max_candidates
                ),
            )
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
        return 0
    required = {
        "surface-image": args.surface_image,
        "material": args.material,
        "thickness-mm": args.thickness_mm,
        "damage-width-mm": args.damage_width_mm,
        "damage-height-mm": args.damage_height_mm,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        parser.error(f"generate requires: {', '.join('--' + name for name in missing)}")
    result = generate(
        GenerationRequest(
            surface_image=args.surface_image,
            material=args.material,
            thickness_mm=args.thickness_mm,
            damage_width_mm=args.damage_width_mm,
            damage_height_mm=args.damage_height_mm,
            damage_location=args.damage_location,
            seed=args.seed,
        ),
        args.output_dir,
        model=args.model,
        checkpoint=args.checkpoint,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())