"""Create a normalized preprocessing dataset split from the validated paired-grid manifest."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _shape_key(entry: dict[str, Any]) -> str:
    shape = entry.get("shape") or []
    if not isinstance(shape, list) or len(shape) != 2:
        raise ValueError(f"entry missing valid shape: {entry}")
    return f"{int(shape[0])}x{int(shape[1])}"


def build_preprocessed_dataset(
    manifest_path: Path | str,
    *,
    output_dir: Path | str,
    seed: int = 42,
    val_fraction: float = 0.2,
) -> dict[str, Any]:
    source = Path(manifest_path)
    manifest = json.loads(source.read_text(encoding="utf-8"))
    entries = manifest.get("plates") if isinstance(manifest, dict) else manifest
    if not isinstance(entries, list):
        raise ValueError(f"manifest does not contain a list of plates: {source}")

    by_shape: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_shape[_shape_key(entry)].append(entry)

    rng = random.Random(seed)
    dataset = {
        "source_manifest": str(source),
        "output_dir": str(output_dir),
        "val_fraction": val_fraction,
        "shapes": {},
        "splits": {"train": [], "val": []},
    }

    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    for shape_name, shape_entries in sorted(by_shape.items()):
        candidates = sorted(shape_entries, key=lambda item: str(item.get("plate_id")))
        rng.shuffle(candidates)
        split_index = max(1, int(round(len(candidates) * (1.0 - val_fraction)))) if len(candidates) > 1 else 0
        train_items = candidates[:split_index]
        val_items = candidates[split_index:]

        shape_dir = target_dir / shape_name
        for split_name, split_items in (("train", train_items), ("val", val_items)):
            split_dir = shape_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            for item in split_items:
                plate_id = str(item.get("plate_id") or "").strip()
                dB_src = ROOT / str(item.get("dB_csv") or "")
                mv_src = ROOT / str(item.get("mV_csv") or "")
                if not dB_src.exists() or not mv_src.exists():
                    raise FileNotFoundError(f"missing CSV pair for plate {plate_id}")
                dB_dst = split_dir / f"{plate_id}_dB.csv"
                mv_dst = split_dir / f"{plate_id}_mV.csv"
                if dB_dst.exists():
                    dB_dst.unlink()
                if mv_dst.exists():
                    mv_dst.unlink()
                shutil.copy2(dB_src, dB_dst)
                shutil.copy2(mv_src, mv_dst)
                dataset["splits"][split_name].append({
                    "plate_id": plate_id,
                    "shape": shape_name,
                    "dB_csv": str(dB_dst.resolve().relative_to(ROOT.resolve())),
                    "mV_csv": str(mv_dst.resolve().relative_to(ROOT.resolve())),
                    "source_dB_csv": str(dB_src.resolve().relative_to(ROOT.resolve())),
                    "source_mV_csv": str(mv_src.resolve().relative_to(ROOT.resolve())),
                })
        dataset["shapes"][shape_name] = {
            "total": len(candidates),
            "train": len(train_items),
            "val": len(val_items),
        }

    (target_dir / "dataset_summary.json").write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    return dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Preprocessing manifest JSON to normalize.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "stage_run" / "normalized_dataset",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    args = parser.parse_args()

    dataset = build_preprocessed_dataset(
        args.manifest,
        output_dir=args.output_dir,
        seed=args.seed,
        val_fraction=args.val_fraction,
    )
    print(json.dumps({
        "output_dir": dataset["output_dir"],
        "train_count": len(dataset["splits"]["train"]),
        "val_count": len(dataset["splits"]["val"]),
        "shape_counts": dataset["shapes"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
