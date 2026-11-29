import tempfile
import unittest
from pathlib import Path

from PIL import Image

from app.dataset.dataset_mapping import build_plate_mapping, write_mapping_table
from app.dataset.dataset_loader import PlateDataset
from app.preprocessing.csv_processor import (
    normalize_plate_id,
    parse_native_csv,
    validate_pair,
)
from app.preprocessing.image_processor import preprocess_surface_image


class Phase3PreprocessingTests(unittest.TestCase):
    def write_grid(self, directory: Path, plate: str, channel: str, height: int = 2, width: int = 3) -> Path:
        path = directory / f"{plate}_140kHz_G1.Pk2Pk.{channel}(G1.Pk2Pk.{channel})_All-Data.csv"
        rows = [[""] + [f"{x} mm" for x in range(width)]]
        rows.extend(
            [f"{y} mm"] + [str(float(x + y + 1)) for x in range(width)]
            for y in range(height)
        )
        path.write_text(
            "\n".join(",".join(row) for row in rows),
            encoding="utf-8",
        )
        return path

    def test_native_csv_parser_preserves_shape_coordinates_and_channel(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_grid(Path(directory), "V1214NC19", "dB", height=2, width=3)
            grid = parse_native_csv(path)
            self.assertEqual(grid.plate_id, "V1214NC19")
            self.assertEqual(grid.channel, "dB")
            self.assertEqual(tuple(grid.values.shape), (2, 3))
            self.assertEqual(grid.xs_mm.tolist(), [0.0, 1.0, 2.0])
            self.assertEqual(grid.ys_mm.tolist(), [0.0, 1.0])

    def test_dB_mV_pair_validation_rejects_shape_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = parse_native_csv(self.write_grid(root, "PLATE1", "dB", height=2, width=3))
            mv = parse_native_csv(self.write_grid(root, "PLATE1", "mV", height=3, width=2))
            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                validate_pair(db, mv)

    def test_plate_mapping_flags_duplicate_copy_but_loads_only_candidate_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "V1214NC19.png"
            Image.new("RGB", (32, 32), "gray").save(image)
            db = self.write_grid(root, "V1214NC19", "dB")
            mv = self.write_grid(root, "V1214NC19", "mV")
            db_copy = root / "copy"
            db_copy.mkdir()
            mv_copy = root / "copy2"
            mv_copy.mkdir()
            (db_copy / db.name).write_bytes(db.read_bytes())
            (mv_copy / mv.name).write_bytes(mv.read_bytes())

            mapping = build_plate_mapping([root])
            entry = next(item for item in mapping if item.plate_id == "V1214NC19")
            self.assertEqual(entry.status, "candidate_pair")
            self.assertTrue(entry.duplicate_pairs)

            output = write_mapping_table(mapping, root / "mapped")
            dataset = PlateDataset(output["json"])
            self.assertEqual(len(dataset), 1)
            surface = dataset.load_surface(0)
            self.assertEqual(surface.shape, (224, 224, 3))

    def test_surface_processor_rejects_tiny_images(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.png"
            Image.new("RGB", (8, 8), "gray").save(path)
            with self.assertRaisesRegex(ValueError, "too small"):
                preprocess_surface_image(path)

    def test_normalized_plate_id_removes_frequency_and_suffix(self) -> None:
        self.assertEqual(
            normalize_plate_id("V-1-214NC46-0.72MM_140kHz.csv"),
            "V1214NC46",
        )


if __name__ == "__main__":
    unittest.main()
