"""Train the transformer on paired raw dB/mV inspection grids."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parents[1]))

from models.inspection_transformer import (
    InspectionTransformer,
    PairedGridDataset,
    save_checkpoint,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = PairedGridDataset(args.input_dir)
    model = InspectionTransformer(
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
    ).to(device)
    grids = dataset.tensors()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_function = nn.SmoothL1Loss()
    model.train()
    final_loss = 0.0
    for epoch in range(args.epochs):
        losses = []
        for grid in grids:
            batch = grid.unsqueeze(0).to(device)
            noise = torch.randn_like(batch) * 0.05
            condition = torch.zeros((1, 8), device=device)
            prediction = model(batch + noise, condition)
            losses.append(loss_function(prediction, batch))
        loss = torch.stack(losses).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = float(loss.detach().cpu())
        if (epoch + 1) % max(1, args.epochs // 5) == 0:
            print(f"epoch={epoch + 1}/{args.epochs} loss={final_loss:.6f}")
    save_checkpoint(
        args.output,
        model,
        dataset.stats,
        dataset.plates,
        dataset.shapes,
        args.epochs,
        final_loss,
    )
    metadata = {
        "device": str(device),
        "plates": dataset.plates,
        "plate_count": len(dataset.plates),
        "epochs": args.epochs,
        "final_loss": final_loss,
        "model": "InspectionTransformer",
        "architecture": model.architecture,
        "target": "paired normalized dB/mV native-shape grid reconstruction",
        "grid_shapes": dataset.shapes,
        "metadata_status": "material/thickness/damage labels unavailable in raw dataset",
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"saved transformer checkpoint: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
