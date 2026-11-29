import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from app.cscan import generate_cscan
from app.hqgan_adapter import HQGANUnavailableError, generate_with_hqgan
from app.hqgan_pipeline import (
    HQGANDiscriminator,
    HQGANGenerator,
    HQGANTrainingPipeline,
    OutputCSVAdapter,
    build_manifest_split,
    predict_internal_damage,
    prepare_hqgan_conditioning,
    validate_hqgan_prediction_inputs,
)
from app.plate_visualization import build_plate_visualization, export_plate_visualization

ROOT = Path(__file__).resolve().parents[1]


class HQGANTrainingPipelineTests(unittest.TestCase):
    def test_prepare_hqgan_conditioning_bundles_all_required_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            surface = Path(directory) / "plate.png"
            Image.new("RGB", (8, 8), "gray").save(surface)
            bundle = prepare_hqgan_conditioning(
                surface,
                material="CFRP",
                thickness_mm=3.5,
                damage_area=12.0,
                damage_location="center",
                config_path=ROOT / "configs" / "hqgan_training_config.json",
            )
            self.assertEqual(bundle.condition.shape, (16,))
            self.assertEqual(bundle.material_code.shape, (4,))
            self.assertEqual(bundle.damage_area.shape, (1,))
            self.assertTrue(torch.isfinite(bundle.condition).all())

    def test_hqgan_generator_and_discriminator_are_shape_safe(self) -> None:
        generator = HQGANGenerator(condition_dim=16, latent_dim=8, channels=2, height=10, width=10)
        discriminator = HQGANDiscriminator(channels=2, height=10, width=10, condition_dim=16)
        noise = torch.randn(2, 8)
        condition = torch.randn(2, 16)
        output = generator(noise, condition)
        logits = discriminator(output, condition)
        self.assertEqual(tuple(output.shape), (2, 2, 10, 10))
        self.assertEqual(tuple(logits.shape), (2, 1))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(logits).all())

    def test_output_csv_adapter_round_trip_preserves_grid_shape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "generated.csv"
            grid = torch.randn(2, 5, 6)
            OutputCSVAdapter.to_csv(grid, csv_path)
            lines = csv_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 31)
            self.assertEqual(lines[0].split(","), ["x_mm", "y_mm", "dB", "mV"])
            self.assertEqual(len(lines[1].split(",")), 4)

    def test_build_manifest_split_respects_plate_boundaries(self) -> None:
        split = build_manifest_split(ROOT / "outputs" / "stage_run" / "preprocessing_manifest.json")
        self.assertTrue(split["train"])
        self.assertTrue(split["val"])
        self.assertTrue(set(split["train"]).isdisjoint(set(split["val"])))

    def test_hqgan_training_pipeline_smoke_test_executes_without_training(self) -> None:
        pipeline = HQGANTrainingPipeline(config_path=ROOT / "configs" / "hqgan_training_config.json")
        report = pipeline.smoke_test(batch_size=2, grid_height=8, grid_width=8)
        self.assertEqual(report["generator_shape"], [2, 2, 8, 8])
        self.assertEqual(report["discriminator_shape"], [2, 1])
        self.assertTrue(report["finite"])

    def test_predict_internal_damage_generates_valid_csv_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "plate.png"
            Image.new("RGB", (16, 16), "gray").save(image)
            checkpoint = root / "compatibility.pt"
            train_hqgan_compatibility_result = HQGANTrainingPipeline.from_manifest(ROOT / "outputs" / "stage_run" / "preprocessing_manifest.json")
            del train_hqgan_compatibility_result
            manifest = ROOT / "outputs" / "stage_run" / "preprocessing_manifest.json"
            from app.hqgan_pipeline import train_hqgan_compatibility
            train_hqgan_compatibility(
                manifest,
                output_checkpoint=checkpoint,
                epochs=1,
                max_samples=2,
                device="cpu",
                seed=7,
            )
            result = predict_internal_damage(
                image,
                "CFRP",
                3.0,
                damage_area=12.5,
                damage_location="center",
                checkpoint_path=checkpoint,
                output_dir=root / "generated_csv",
            )
            self.assertEqual(result["status"], "generated")
            self.assertTrue(Path(result["generated_csv"]).is_file())
            self.assertTrue(Path(result["metadata_path"]).is_file())
            self.assertEqual(result["channel_count"], 2)

    def test_validate_hqgan_prediction_inputs_rejects_invalid_thickness(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "plate.png"
            Image.new("RGB", (8, 8), "gray").save(image)
            with self.assertRaisesRegex(ValueError, "positive finite"):
                validate_hqgan_prediction_inputs(image, "CFRP", 0.0)

    def test_generate_with_hqgan_rejects_invalid_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            checkpoint.write_bytes(b"not a valid checkpoint")
            with self.assertRaises(HQGANUnavailableError):
                generate_with_hqgan(
                    checkpoint=checkpoint,
                    request=type(
                        "Request",
                        (),
                        {"surface_image": Path(directory) / "plate.png", "material": "CFRP", "thickness_mm": 3.0, "damage_width_mm": 10.0, "damage_height_mm": 5.0, "damage_location": "center", "seed": 42},
                    )(),
                )

    def test_generate_cscan_accepts_coordinate_csv_and_saves_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "prediction.csv"
            csv_path.write_text(
                "x_mm,y_mm,dB,mV\n"
                "0,0,-52.3,8.1\n"
                "1,0,-51.8,8.2\n"
                "0,1,-50.9,8.4\n"
                "1,1,-50.2,8.7\n",
                encoding="utf-8",
            )
            png_path = Path(directory) / "prediction.png"
            result = generate_cscan(csv_path, png_path, channel="mV")
            self.assertEqual(result["channel"], "mV")
            self.assertTrue(png_path.is_file())
            self.assertTrue(Path(result["metadata_path"]).is_file())
            self.assertEqual(result["width"], 2)
            self.assertEqual(result["height"], 2)

    def test_plate_visualization_builds_mode_b_surface_payload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "prediction.csv"
            csv_path.write_text(
                "x_mm,y_mm,dB,mV\n"
                "0,0,-52.3,8.1\n"
                "1,0,-51.8,8.2\n"
                "0,1,-50.9,8.4\n"
                "1,1,-50.2,8.7\n",
                encoding="utf-8",
            )
            payload = build_plate_visualization(csv_path, mode="mode_b")
            self.assertEqual(payload["mode"], "mode_b")
            self.assertEqual(payload["channel"], "dB")
            self.assertEqual(len(payload["response_surface"]["x"]), 2)
            self.assertEqual(len(payload["response_surface"]["y"]), 2)
            self.assertEqual(len(payload["response_surface"]["z"]), 2)
            output = Path(directory) / "plate_visualization.json"
            written = export_plate_visualization(csv_path, output, mode="mode_b")
            self.assertTrue(output.is_file())
            self.assertEqual(written["mode"], "mode_b")


if __name__ == "__main__":
    unittest.main()
