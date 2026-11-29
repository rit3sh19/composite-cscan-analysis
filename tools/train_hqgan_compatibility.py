"""Run a best-effort HQGAN-compatible training loop on the validated native-grid set."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.hqgan_pipeline import train_hqgan_compatibility

if __name__ == "__main__":
    import argparse

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=root / "outputs" / "stage_run" / "preprocessing_manifest.json")
    parser.add_argument("--checkpoint", type=Path, default=root / "models" / "hqgan_compatibility.pt")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = train_hqgan_compatibility(
        args.manifest,
        output_checkpoint=args.checkpoint,
        epochs=args.epochs,
        max_samples=args.max_samples,
        device=args.device,
        learning_rate=args.learning_rate,
        latent_dim=args.latent_dim,
        seed=args.seed,
    )
    print(result)
