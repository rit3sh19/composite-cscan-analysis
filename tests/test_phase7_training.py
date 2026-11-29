import unittest

import numpy as np

from backend.model.train import (
    held_out_metrics,
    leave_one_plate_out_splits,
    mean_training_baseline,
    spatial_correlation,
)
from backend.model.train_pipeline import _json_safe, _safe_mean_std


class Phase7TrainingTests(unittest.TestCase):
    def test_leave_one_plate_out_has_disjoint_folds(self) -> None:
        splits = leave_one_plate_out_splits(["A", "B", "C"])
        self.assertEqual(len(splits), 3)
        for train_ids, held_ids in splits:
            self.assertEqual(len(held_ids), 1)
            self.assertTrue(set(train_ids).isdisjoint(set(held_ids)))
            self.assertEqual(set(train_ids) | set(held_ids), {"A", "B", "C"})

    def test_leave_one_plate_out_requires_two_plates(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two"):
            leave_one_plate_out_splits(["A"])

    def test_mean_training_baseline_preserves_grid_shape(self) -> None:
        baseline = mean_training_baseline([
            np.ones((2, 3, 4), dtype=np.float32),
            np.full((2, 3, 4), 3.0, dtype=np.float32),
        ])
        self.assertEqual(baseline.shape, (2, 3, 4))
        np.testing.assert_allclose(baseline, 2.0)

    def test_held_out_metrics_are_computed_not_fabricated(self) -> None:
        reference = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
        prediction = reference + 1.0
        metrics = held_out_metrics(prediction, reference)
        self.assertEqual(metrics["mae"], 1.0)
        self.assertAlmostEqual(metrics["rmse"], 1.0)
        self.assertGreaterEqual(metrics["spatial_correlation"], 0.99)

    def test_spatial_correlation_is_nan_for_constant_values(self) -> None:
        result = spatial_correlation(
            np.ones((2, 2), dtype=np.float32),
            np.ones((2, 2), dtype=np.float32),
        )
        self.assertTrue(np.isnan(result))

    def test_undefined_metrics_serialize_as_null(self) -> None:
        self.assertEqual(_safe_mean_std([float("nan")]), {"mean": None, "std": None, "n": 0})
        self.assertEqual(_json_safe({"correlation": float("nan")}), {"correlation": None})


if __name__ == "__main__":
    unittest.main()
