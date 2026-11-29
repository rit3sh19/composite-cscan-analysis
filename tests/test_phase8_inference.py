import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from app.preprocessing.csv_processor import write_prediction_csv
from backend.model.inference import (
    CompositeInferenceEngine,
    _validate_axis,
    _validate_unknown_parameter_inputs,
)


class Phase8InferenceTests(unittest.TestCase):
    def test_prediction_csv_contains_only_explicit_coordinates_and_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.csv"
            db = np.array([[-50.0, -51.0], [-52.0, -53.0]], dtype=np.float32)
            mv = np.array([[10.0, 11.0], [12.0, 13.0]], dtype=np.float32)
            result = write_prediction_csv(
                path,
                db,
                mv,
                xs_mm=np.array([0.0, 1.0]),
                ys_mm=np.array([0.0, 1.0]),
            )
            self.assertEqual(result, path)
            with path.open(newline="", encoding="utf-8") as source:
                rows = list(csv.reader(source))
            self.assertEqual(rows[0], ["x_mm", "y_mm", "dB", "mV"])
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[1], ["0", "0", "-50", "10"])

    def test_prediction_csv_rejects_shape_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.csv"
            with self.assertRaisesRegex(ValueError, "matching shapes"):
                write_prediction_csv(
                    path,
                    np.zeros((2, 3), dtype=np.float32),
                    np.zeros((3, 2), dtype=np.float32),
                )

    def test_prediction_csv_rejects_non_finite_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.csv"
            with self.assertRaisesRegex(ValueError, "finite"):
                write_prediction_csv(
                    path,
                    np.array([[np.nan]], dtype=np.float32),
                    np.array([[1.0]], dtype=np.float32),
                )

    def test_inference_engine_requires_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                CompositeInferenceEngine(Path(directory) / "missing.pt")

    def test_unknown_metadata_checkpoint_requires_zero_sentinels(self) -> None:
        _validate_unknown_parameter_inputs(
            torch.zeros((1, 4), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.long),
        )
        with self.assertRaisesRegex(ValueError, "unknown parameters"):
            _validate_unknown_parameter_inputs(
                torch.tensor([[2.0, 3.0, 4.0, 5.0]]),
                torch.zeros((1,), dtype=torch.long),
            )

    def test_inference_coordinates_must_match_checkpoint_grid(self) -> None:
        expected = np.linspace(10.0, 109.0, 100, dtype=np.float32)
        np.testing.assert_array_equal(_validate_axis(None, expected, "Y"), expected)
        with self.assertRaisesRegex(ValueError, "checkpoint physical grid"):
            _validate_axis(np.arange(100, dtype=np.float32), expected, "Y")


if __name__ == "__main__":
    unittest.main()
