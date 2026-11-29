"""Command-line entry point for plate-level composite model training."""

from backend.model.train_pipeline import (
    held_out_metrics,
    k_fold_plate_splits,
    leave_one_plate_out_splits,
    main,
    mean_training_baseline,
    set_fixed_seed,
    spatial_correlation,
    train,
)

__all__ = [
    "held_out_metrics",
    "k_fold_plate_splits",
    "leave_one_plate_out_splits",
    "mean_training_baseline",
    "set_fixed_seed",
    "spatial_correlation",
    "train",
]


if __name__ == "__main__":
    raise SystemExit(main())
