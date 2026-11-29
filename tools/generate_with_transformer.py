"""Generate native-shape mV/dB transformer outputs.

This is a reconstruction experiment until the dataset includes verified
surface-image and damage labels. It does not claim hidden-damage prediction.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1]))

from app.cscan import load_measurement_csv, write_heatmap
from app.validation import GenerationRequest, validate_request
from models.inspection_transformer import (
    damage_mask,
    image_condition,
    load_checkpoint,
)


def _condition(request: GenerationRequest, device: torch.device, height: int, width: int) -> torch.Tensor:
    location = {
        "center": (0.5, 0.5),
        "top_left": (0.2, 0.2),
        "top_right": (0.8, 0.2),
        "bottom_left": (0.2, 0.8),
        "bottom_right": (0.8, 0.8),
    }[request.damage_location]
    image = image_condition(request.surface_image)
    return torch.tensor(
        [[
            request.thickness_mm / 10.0,
            request.damage_width_mm / max(width, 1),
            request.damage_height_mm / max(height, 1),
            location[0], location[1],
            float(image[0]), float(image[1]), float(image[2]),
        ]],
        dtype=torch.float32,
        device=device,
    )


def _write_native_csv(path: Path, values: torch.Tensor) -> None:
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow([""] + [f"{x} mm" for x in range(values.shape[1])])
        for y, row in enumerate(values.tolist()):
            writer.writerow([f"{y} mm"] + [f"{value:.9g}" for value in row])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--surface-image", type=Path, required=True)
    parser.add_argument("--material", required=True)
    parser.add_argument("--thickness-mm", type=float, required=True)
    parser.add_argument("--damage-width-mm", type=float, required=True)
    parser.add_argument("--damage-height-mm", type=float, required=True)
    parser.add_argument("--damage-location", choices=("center", "top_left", "top_right", "bottom_left", "bottom_right"), default="center")
    parser.add_argument("--grid-height", type=int, required=True)
    parser.add_argument("--grid-width", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    request = GenerationRequest(
        surface_image=args.surface_image, material=args.material,
        thickness_mm=args.thickness_mm, damage_width_mm=args.damage_width_mm,
        damage_height_mm=args.damage_height_mm, damage_location=args.damage_location,
    )
    validate_request(request)
    if args.grid_height < 1 or args.grid_width < 1:
        parser.error("grid dimensions must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    condition = _condition(request, device, args.grid_height, args.grid_width)
    input_grid = torch.zeros((1, 2, args.grid_height, args.grid_width), device=device)
    with torch.no_grad():
        prediction = model(input_grid, condition)[0].cpu()
    prediction = prediction * checkpoint["std"].reshape(2, 1, 1) + checkpoint["mean"].reshape(2, 1, 1)
    mask = damage_mask(
        request.damage_width_mm, request.damage_height_mm, request.damage_location,
        torch.device("cpu"), args.grid_height, args.grid_width,
    )
    prediction = prediction + mask.unsqueeze(0) * prediction.abs().mean(dim=(1, 2), keepdim=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = (("dB", prediction[0]), ("mV", prediction[1]))
    outputs = {}
    for channel, values in names:
        csv_path = args.output_dir / f"generated_{channel}.csv"
        png_path = args.output_dir / f"predicted_{channel}.png"
        _write_native_csv(csv_path, values)
        grid = load_measurement_csv(csv_path)
        write_heatmap(grid, png_path)
        outputs[channel] = {"csv": str(csv_path), "image": str(png_path)}
    print({"model": "InspectionTransformerVariableGrid", "device": str(device), "outputs": outputs,
           "metadata_status": "reconstruction only; verified image-to-damage labels are required"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
