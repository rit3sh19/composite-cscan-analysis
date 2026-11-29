import tempfile
import unittest
from pathlib import Path

from app.cscan import generate_cscan
from app.dent_detection import run_dent_detection
from app.visual_anomaly import screen_visual_anomalies
from app.scan_reference import generate_scan_reference
from app.ply_surface import analyze_ply_surface
from app.hqgan_adapter import HQGANUnavailableError, generate_with_hqgan
from app.pipeline import generate
from app.raw_reference import find_measurement_pair
from app.validation import GenerationRequest
from app.web import FORM, generate_transformer_web
from models.inspection_transformer import PairedGridDataset
from tools.setup_yolo_dataset import initialize_dataset
from tools.build_dataset_index import build_plate_inventory
from tools.validate_yolo_dataset import validate as validate_yolo


class NewPipelineTests(unittest.TestCase):
    def test_scan_reference_finds_joint_same_plate_csv_anomaly(self) -> None:
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / "data" / "surface"
            image_dir.mkdir(parents=True)
            surface = image_dir / "PLATE-1.png"
            Image.new("RGB", (200, 200), "gray").save(surface)
            scans = root / "data" / "scans"
            scans.mkdir()
            db_values = np.full((20, 20), -46.0)
            mv_values = np.full((20, 20), 10.0)
            db_values[14:18, 3:7] = -60.0
            mv_values[14:18, 3:7] = 18.0
            for channel, values in (("dB", db_values), ("mV", mv_values)):
                path = scans / f"PLATE1_140kHz_G1.Pk2Pk.{channel}(x)_All-Data.csv"
                rows = [[""] + [f"{x} mm" for x in range(values.shape[1])]]
                rows.extend(
                    [[f"{y} mm"] + [str(value) for value in row]
                     for y, row in enumerate(values)]
                )
                path.write_text(
                    "\n".join(",".join(row) for row in rows),
                    encoding="utf-8",
                )

            report = generate_scan_reference(
                surface,
                root / "reference",
                data_root=root / "data",
            )
            self.assertEqual(report["status"], "same_plate_scan_reference")
            self.assertEqual(report["grid_shape"], [20, 20])
            self.assertTrue(report["source_dB_csv"].endswith(".dB(x)_All-Data.csv"))
            self.assertGreater(report["regions"][0]["relative_score"], 1.0)
            left, top, right, bottom = report["regions"][0]["grid_bbox_indices"]
            self.assertLess(left, 8)
            self.assertGreater(right, 3)
            self.assertLess(top, 18)
            self.assertGreater(bottom, 14)
            self.assertEqual(len(report["surface_overlays_by_orientation_hypothesis"]), 4)
            self.assertTrue(Path(report["surface_overlays_by_orientation_hypothesis"]["direct"]).is_file())
            self.assertTrue((root / "reference" / "reference_dB_cscan.png").is_file())
            self.assertTrue((root / "reference" / "scan_reference_report.json").is_file())

    def test_visual_anomaly_screen_writes_review_image_and_report(self) -> None:
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = np.full((128, 128, 3), 128, dtype=np.uint8)
            values[45:70, 50:75] = 230
            source = root / "plate.png"
            Image.fromarray(values).save(source)
            report = screen_visual_anomalies(
                source,
                root / "screened",
                window_size=32,
                max_candidates=3,
                minimum_score=1.0,
            )
            self.assertEqual(report["status"], "screened")
            self.assertEqual(report["method"], "local_contrast_visual_anomaly_heuristic")
            self.assertGreater(report["candidate_count"], 0)
            self.assertTrue(Path(report["images"][0]["annotated_image"]).is_file())
            self.assertTrue((root / "screened" / "visual_candidates.json").is_file())
            self.assertIn("not dent detections", report["warning"])

    def test_visual_anomaly_screen_rejects_bad_window_size(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "at least 16"):
                screen_visual_anomalies(
                    Path(directory) / "missing.png",
                    Path(directory) / "out",
                    window_size=8,
                )

    def test_multiscale_dog_screen_finds_synthetic_dent_like_blob(self) -> None:
        from PIL import Image, ImageDraw

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = Image.new("L", (256, 256), 128)
            draw = ImageDraw.Draw(image)
            for y in range(256):
                for x in range(256):
                    texture = 5 if ((x // 4 + y // 4) % 2) else -5
                    image.putpixel((x, y), 128 + texture)
            draw.ellipse((104, 104, 152, 152), fill=75)
            draw.ellipse((108, 108, 148, 148), outline=235, width=4)
            source = root / "plate.png"
            image.convert("RGB").save(source)

            report = screen_visual_anomalies(
                source,
                root / "screened",
                window_size=32,
                max_candidates=4,
                method="multiscale_dog",
            )

            self.assertEqual(
                report["method"], "multiscale_dog_surface_texture_heuristic"
            )
            self.assertGreater(report["candidate_count"], 0)
            self.assertTrue(Path(report["score_maps"][0]).is_file())
            boxes = report["images"][0]["candidates"]
            self.assertTrue(any(
                candidate["bbox_xyxy_px"][0] <= 128
                and candidate["bbox_xyxy_px"][1] <= 128
                and candidate["bbox_xyxy_px"][2] >= 128
                and candidate["bbox_xyxy_px"][3] >= 128
                for candidate in boxes
            ))

    def test_ply_surface_projection_finds_synthetic_depression(self) -> None:
        import struct
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            side = 40
            texture_path = root / "plate_texture.png"
            Image.new("RGB", (128, 128), (128, 128, 128)).save(texture_path)
            ply_path = root / "plate.ply"
            faces = 2 * (side - 1) ** 2
            header = (
                "ply\n"
                "format binary_little_endian 1.0\n"
                "comment TextureFile plate_texture.png\n"
                f"element vertex {side * side}\n"
                "property float x\n"
                "property float y\n"
                "property float z\n"
                "property float nx\n"
                "property float ny\n"
                "property float nz\n"
                f"element face {faces}\n"
                "property list uchar int vertex_indices\n"
                "property list uchar float texcoord\n"
                "end_header\n"
            ).encode("ascii")
            vertices = bytearray()
            for y in range(side):
                for x in range(side):
                    distance_squared = (x - 20) ** 2 + (y - 20) ** 2
                    depression = -0.8 if distance_squared <= 16 else 0.0
                    z = 0.002 * x * x + 0.01 * y + depression
                    vertices.extend(struct.pack("<6f", x, y, z, 0.0, 0.0, 1.0))
            face_data = bytearray()
            for y in range(side - 1):
                for x in range(side - 1):
                    a = y * side + x
                    b = a + 1
                    c = a + side
                    d = c + 1
                    for triangle in ((a, b, d), (a, d, c)):
                        uv_values = []
                        for index in triangle:
                            vx, vy = index % side, index // side
                            uv_values.extend((vx / (side - 1), vy / (side - 1)))
                        face_data.extend(b"\x03")
                        face_data.extend(struct.pack("<3i", *triangle))
                        face_data.extend(b"\x06")
                        face_data.extend(struct.pack("<6f", *uv_values))
            ply_path.write_bytes(header + vertices + face_data)

            report = analyze_ply_surface(ply_path, root / "analysis")

            self.assertEqual(report["vertex_count"], side * side)
            self.assertEqual(report["triangle_count"], faces)
            self.assertGreater(report["texture_coverage_fraction"], 0.0)
            self.assertTrue(
                any(
                    left <= 20 <= right and top <= 20 <= bottom
                    for candidate in report["regions"]
                    for left, top, right, bottom in [
                        candidate["bbox_surface_xy_coordinate_units"]
                    ]
                )
            )
            self.assertTrue(
                any(
                    candidate["candidate_type"] == "depression_candidate"
                    and candidate["median_signed_residual_coordinate_units"] < 0
                    for candidate in report["regions"]
                )
            )
            self.assertTrue(Path(report["candidate_overlay"]).is_file())
            self.assertTrue(Path(report["physical_candidate_map"]).is_file())
            self.assertTrue((root / "analysis" / "ply_surface_report.json").is_file())

    def test_dent_detection_saves_boxes_overlay_and_empty_results(self) -> None:
        from PIL import Image
        import numpy as np

        class Boxes:
            xyxy = [[1, 2, 6, 7]]
            conf = [0.91]
            cls = [0]

            def __len__(self):
                return 1

        class Result:
            boxes = Boxes()
            names = {0: "dent"}

            def plot(self):
                return np.zeros((8, 8, 3), dtype=np.uint8)

        class Model:
            names = {0: "dent"}

            def predict(self, **kwargs):
                return [Result()]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "plate.png"
            Image.new("RGB", (8, 8), "gray").save(image_path)
            weights = root / "dent.pt"
            weights.write_bytes(b"test checkpoint")
            report = run_dent_detection(
                weights,
                image_path,
                root / "results",
                model=Model(),
            )
            self.assertEqual(report["image_count"], 1)
            self.assertEqual(report["detection_count"], 1)
            self.assertEqual(report["images"][0]["detections"][0]["class_name"], "dent")
            self.assertTrue(Path(report["images"][0]["annotated_image"]).is_file())
            self.assertTrue((root / "results" / "detections.json").is_file())

    def test_dent_detection_rejects_missing_weights_and_bad_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "plate.png"
            from PIL import Image
            Image.new("RGB", (8, 8), "gray").save(source)
            with self.assertRaisesRegex(FileNotFoundError, "trained dent checkpoint"):
                run_dent_detection(root / "missing.pt", source, root / "out")
            weights = root / "dent.pt"
            weights.write_bytes(b"test checkpoint")
            with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                run_dent_detection(weights, source, root / "out", confidence=1.2)

    def test_dent_detection_rejects_non_dent_checkpoint(self) -> None:
        from PIL import Image

        class Model:
            names = {0: "person"}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "plate.png"
            Image.new("RGB", (8, 8), "gray").save(source)
            weights = root / "generic.pt"
            weights.write_bytes(b"test checkpoint")
            with self.assertRaisesRegex(ValueError, "class named 'dent'"):
                run_dent_detection(weights, source, root / "out", model=Model())

    def test_baseline_generates_csv_and_png(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "plate.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\n")
            output = root / "outputs"
            result = generate(
                GenerationRequest(
                    surface_image=image,
                    material="CFRP",
                    thickness_mm=3.0,
                    damage_width_mm=20.0,
                    damage_height_mm=15.0,
                    damage_location="center",
                ),
                output,
                model="baseline",
                checkpoint=root / "missing.pt",
            )
            self.assertEqual(result["status"], "complete")
            self.assertTrue((output / "generated_plate.csv").is_file())
            self.assertTrue((output / "predicted_cscan.png").is_file())

    def test_raw_reference_matches_surface_plate_names_without_frequency_suffix(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        surface_image = project_root / "data" / "02-02-2026 COMP DATA" / "V-1-214NC21" / "V-1-214NC21.png"
        db_csv, mv_csv = find_measurement_pair(surface_image, project_root / "data")
        self.assertIn("V1214NC21", db_csv.name)
        self.assertIn("V1214NC21", mv_csv.name)

    def test_raw_reference_uses_parent_plate_id_when_image_basename_is_short(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plate_dir = root / "V-1-214NC19"
            plate_dir.mkdir()
            photo = plate_dir / "214NC19.png"
            photo.write_bytes(b"placeholder")
            scans = root / "scans"
            scans.mkdir()
            for channel in ("dB", "mV"):
                (scans / f"V1214NC19_140kHz_G1.Pk2Pk.{channel}(x)_All-Data.csv").write_text(
                    "x", encoding="utf-8"
                )
            db_csv, mv_csv = find_measurement_pair(photo, root)
            self.assertIn("V1214NC19", db_csv.name)
            self.assertIn("V1214NC19", mv_csv.name)

    def test_dataset_inventory_tracks_real_plate_pairs(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        inventory = build_plate_inventory(project_root / "data")
        self.assertTrue(inventory)
        entry = next(item for item in inventory if item["plate_id"] == "V1214NC21")
        self.assertTrue(entry["dB_csv"])
        self.assertTrue(entry["mV_csv"])

    def test_cscan_rejects_wrong_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            path.write_text("x,y\n1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                generate_cscan(path, Path(directory) / "out.png")

    def test_hqgan_adapter_fails_without_original_architecture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint")
            with self.assertRaises(HQGANUnavailableError):
                generate_with_hqgan(checkpoint=checkpoint)

    def test_web_form_contains_required_inputs(self) -> None:
        for field in (
            "surface_image",
            "material",
            "thickness_mm",
            "damage_width_mm",
            "damage_height_mm",
            "damage_location",
        ):
            self.assertIn(f'name="{field}"', FORM)

    def test_transformer_dataset_preserves_variable_grid_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for plate, height, width in (("A", 3, 4), ("B", 4, 3), ("C", 3, 4)):
                for channel in ("dB", "mV"):
                    path = root / f"{plate}_140kHz_G1.Pk2Pk.{channel}(x)_All-Data.csv"
                    rows = [[""] + [f"{x} mm" for x in range(width)]]
                    rows.extend(
                        [[f"{y} mm"] + [str(x + y + 1) for x in range(width)] for y in range(height)]
                    )
                    path.write_text(
                        "\n".join(",".join(row) for row in rows),
                        encoding="utf-8",
                    )
            dataset = PairedGridDataset(root)
            self.assertEqual(sorted(dataset.shapes), [(3, 4), (4, 3)])
            self.assertEqual(len(dataset.tensors()), 3)

    def test_yolo_validator_accepts_normalized_boxes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val"):
                image_dir = root / "images" / split
                label_dir = root / "labels" / split
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                image_path = image_dir / "plate.png"
                from PIL import Image
                Image.new("RGB", (8, 8), "black").save(image_path)
                (label_dir / "plate.txt").write_text("0 0.5 0.5 0.2 0.3\n", encoding="utf-8")
            stats = validate_yolo(root)
            self.assertEqual(stats["boxes"], 2)

    def test_yolo_dataset_initializer_creates_dent_config_and_splits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "yolo_dataset"
            config_path = initialize_dataset(root)
            self.assertTrue(config_path.is_file())
            self.assertIn("0: dent", config_path.read_text(encoding="utf-8"))
            for split in ("train", "val"):
                self.assertTrue((root / "images" / split).is_dir())
                self.assertTrue((root / "labels" / split).is_dir())
            with self.assertRaises(FileExistsError):
                initialize_dataset(root)

    def test_yolo_validator_rejects_boxes_outside_image(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val"):
                image_dir = root / "images" / split
                label_dir = root / "labels" / split
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                from PIL import Image
                Image.new("RGB", (8, 8), "black").save(image_dir / "plate.png")
                (label_dir / "plate.txt").write_text("0 0.95 0.5 0.2 0.3\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stay within image bounds"):
                validate_yolo(root)

    def test_transformer_web_generates_two_channels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "plate.png"
            from PIL import Image
            Image.new("RGB", (16, 16), "gray").save(image)
            result = generate_transformer_web(
                GenerationRequest(image, "CFRP", 3.0, 20.0, 15.0, "center"),
                root / "output",
                Path("models/inspection_transformer_deep.pt"),
            )
            self.assertEqual(set(result["predicted_channels"]), {"dB", "mV"})
            self.assertTrue((root / "output" / "inspection_report.json").is_file())


if __name__ == "__main__":
    unittest.main()
