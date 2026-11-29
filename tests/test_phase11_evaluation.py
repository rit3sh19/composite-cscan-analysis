import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend.evaluation.evaluate import (
    csv_metrics,
    mean_csv_baseline,
    write_evaluation_report,
)


class Phase11EvaluationTests(unittest.TestCase):
    def test_csv_metrics_are_exactly_computed(self) -> None:
        reference = np.zeros((2, 2), dtype=np.float32)
        prediction = np.ones((2, 2), dtype=np.float32)
        metrics = csv_metrics(prediction, reference)
        self.assertEqual(metrics["mae"], 1.0)
        self.assertEqual(metrics["mse"], 1.0)
        self.assertEqual(metrics["rmse"], 1.0)

    def test_mean_baseline_is_not_fabricated(self) -> None:
        baseline = mean_csv_baseline([
            np.zeros((2, 2), dtype=np.float32),
            np.full((2, 2), 2.0, dtype=np.float32),
        ])
        np.testing.assert_array_equal(baseline, np.ones((2, 2), dtype=np.float32))

    def test_evaluation_report_marks_missing_verification_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evaluation.json"
            result = write_evaluation_report(
                path,
                per_plate=[],
                aggregate={"status": "no_unseen_plate_results"},
            )
            self.assertTrue(result.is_file())
            import json
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("without_verified", payload["cscan_metrics"])
            self.assertIn("without_reliable", payload["defect_localization"])


if __name__ == "__main__":
    unittest.main()
