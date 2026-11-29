import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app.cscan import write_png
from backend.cscan.cscan_generator import build_matrix, generate_cscan


class Phase9CScanGeneratorTests(unittest.TestCase):
    def test_coordinate_csv_builds_width_by_length_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "prediction.csv"
            csv_path.write_text(
                "x_mm,y_mm,mV\n"
                "0,0,10\n"
                "1,0,11\n"
                "0,1,12\n"
                "1,1,13\n",
                encoding="utf-8",
            )
            matrix, xs, ys, channel = build_matrix(csv_path)
            self.assertEqual(matrix.shape, (2, 2))
            self.assertEqual(tuple(xs.tolist()), (0.0, 1.0))
            self.assertEqual(tuple(ys.tolist()), (0.0, 1.0))
            self.assertEqual(channel, "mV")

    def test_missing_cell_is_interpolated_from_csv_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "prediction.csv"
            csv_path.write_text(
                "X,Y,signal\n"
                "0,0,1\n"
                "1,0,2\n"
                "0,1,3\n",
                encoding="utf-8",
            )
            matrix, _, _, _ = build_matrix(csv_path)
            self.assertFalse(np.isnan(matrix).any())
            self.assertTrue(np.isfinite(matrix[1, 1]))

    def test_generated_cscan_png_and_metadata_come_from_csv_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "prediction.csv"
            csv_path.write_text(
                "x_mm,y_mm,dB\n"
                "0,0,-50\n"
                "1,0,-51\n"
                "0,1,-52\n"
                "1,1,-53\n",
                encoding="utf-8",
            )
            report = generate_cscan(csv_path, root / "prediction.png")
            self.assertEqual(report["channel"], "dB")
            self.assertEqual(report["width"], 2)
            self.assertEqual(report["height"], 2)
            self.assertTrue((root / "prediction.png").is_file())
            self.assertTrue((root / "prediction.json").is_file())

    def test_cscan_rejects_missing_coordinate_column(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "bad.csv"
            csv_path.write_text("x,value\n0,1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "X, Y"):
                build_matrix(csv_path)

    def test_training_cscan_writer_uses_the_same_jet_palette(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "prediction.csv"
            csv_path.write_text(
                "x_mm,y_mm,signal\n"
                "0,0,0\n"
                "1,0,1\n",
                encoding="utf-8",
            )
            expected_path = root / "expected.png"
            actual_path = root / "actual.png"
            generate_cscan(csv_path, expected_path)
            write_png([[0.0, 1.0]], actual_path)
            with Image.open(expected_path) as expected, Image.open(actual_path) as actual:
                np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


if __name__ == "__main__":
    unittest.main()
