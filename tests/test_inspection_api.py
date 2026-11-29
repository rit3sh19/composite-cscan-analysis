import asyncio
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import UploadFile
from PIL import Image

from backend import main
from backend.api import routes


class InspectionStreamingTests(unittest.TestCase):
    def test_health_reports_missing_deployment_checkpoint(self) -> None:
        with patch.object(main, "find_checkpoint", return_value=None):
            health = asyncio.run(main.health())

        self.assertEqual(
            health,
            {
                "status": "ok",
                "inference_ready": False,
                "inference_mode": "unavailable",
            },
        )

    def test_explicit_experimental_checkpoint_is_not_mislabeled_as_deployment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "best.pt"
            checkpoint.write_bytes(b"checkpoint")
            with patch.object(routes, "CHECKPOINT_CANDIDATES", ()), patch.dict(
                os.environ,
                {routes.EXPERIMENTAL_CHECKPOINT_ENV: str(checkpoint)},
            ):
                selected = routes.find_checkpoint()

        self.assertEqual(selected, checkpoint)
        self.assertEqual(routes.checkpoint_mode(selected), "exploratory_demo")

    def test_generation_streams_backend_steps_and_blocks_without_checkpoint(self) -> None:
        image_buffer = io.BytesIO()
        Image.new("RGB", (32, 32), "white").save(image_buffer, format="PNG")

        async def submit_inspection() -> tuple[str, list[dict[str, object]]]:
            with tempfile.TemporaryDirectory() as temporary:
                with patch.object(
                    routes,
                    "INSPECTIONS_ROOT",
                    Path(temporary) / "inspections",
                ), patch.object(routes, "find_checkpoint", return_value=None):
                    response = await routes.generate_inspection(
                        surface_image=UploadFile(
                            filename="surface.png",
                            file=io.BytesIO(image_buffer.getvalue()),
                        ),
                        material="CFRP",
                        thickness_mm=2.5,
                        layup="0/90",
                        plies=4,
                        component_id="",
                        inspection_depth_mm=None,
                        grid_height=100,
                        grid_width=55,
                    )
                    payload = bytearray()
                    async for chunk in response.body_iterator:
                        payload.extend(chunk)
                    events = [
                        json.loads(line)
                        for line in payload.decode("utf-8").splitlines()
                    ]
                    return response.media_type or "", events

        media_type, events = asyncio.run(submit_inspection())

        self.assertEqual(media_type, "application/x-ndjson")
        self.assertEqual(
            [(event["step"], event["status"]) for event in events],
            [
                ("upload", "complete"),
                ("preprocessing", "active"),
                ("preprocessing", "complete"),
                ("feature_extraction", "blocked"),
                ("complete", "failed"),
            ],
        )
        self.assertIn("No trained composite checkpoint", events[-2]["error"])

    def test_generation_streams_model_stages_as_they_run(self) -> None:
        image_buffer = io.BytesIO()
        Image.new("RGB", (32, 32), "white").save(image_buffer, format="PNG")

        async def submit_inspection() -> list[dict[str, object]]:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                checkpoint = root / "model.pt"
                checkpoint.write_bytes(b"checkpoint")
                inspections_root = root / "outputs" / "inspections"

                class FakeEngine:
                    checkpoint_info = {
                        "architecture": {
                            "layers": 3,
                            "d_model": 128,
                            "heads": 4,
                        }
                    }

                    def predict(
                        self,
                        _surface_path: Path,
                        *,
                        output_csv: Path,
                        output_cscan: Path,
                        progress_callback,
                        **_kwargs,
                    ):
                        for step in (
                            "image_preprocessing",
                            "feature_extraction",
                            "transformer_encoding",
                            "latent_representation",
                            "cnn_generation",
                            "csv_generated",
                            "cscan_generated",
                        ):
                            progress_callback(step, "active")
                            time.sleep(0.005)
                            progress_callback(step, "complete")
                        output_csv.parent.mkdir(parents=True, exist_ok=True)
                        output_csv.write_text("x_mm,y_mm,dB,mV\n", encoding="utf-8")
                        output_cscan.write_bytes(b"image")
                        return SimpleNamespace(
                            csv_path=output_csv,
                            cscan_path=output_cscan,
                            cscan_metadata={
                                "x_min_mm": 0.0,
                                "x_max_mm": 54.0,
                                "y_min_mm": 10.0,
                                "y_max_mm": 109.0,
                            },
                            target_shape=(100, 55),
                            parameter_mode="unknown",
                        )

                def make_report(inspection_dir: Path, _metadata: dict[str, object]) -> Path:
                    report_path = inspection_dir / "inspection_report.pdf"
                    report_path.write_bytes(b"%PDF-test")
                    return report_path

                with patch.object(routes, "ROOT", root), patch.object(
                    routes, "OUTPUT_ROOT", root / "outputs"
                ), patch.object(
                    routes, "INSPECTIONS_ROOT", inspections_root
                ), patch.object(
                    routes, "find_checkpoint", return_value=checkpoint
                ), patch(
                    "backend.model.inference.CompositeInferenceEngine",
                    return_value=FakeEngine(),
                ), patch.object(
                    routes, "generate_inspection_report", side_effect=make_report
                ):
                    response = await routes.generate_inspection(
                        surface_image=UploadFile(
                            filename="surface.png",
                            file=io.BytesIO(image_buffer.getvalue()),
                        ),
                        material=None,
                        thickness_mm=None,
                        layup=None,
                        plies=None,
                        component_id="",
                        inspection_depth_mm=None,
                        grid_height=100,
                        grid_width=55,
                    )
                    return [
                        json.loads(chunk.decode("utf-8"))
                        async for chunk in response.body_iterator
                    ]

        events = asyncio.run(submit_inspection())
        statuses = [(event["step"], event["status"]) for event in events]
        self.assertEqual(
            statuses[:4],
            [
                ("upload", "complete"),
                ("preprocessing", "active"),
                ("preprocessing", "complete"),
                ("image_preprocessing", "active"),
            ],
        )
        self.assertEqual(
            statuses[-3:],
            [
                ("report_generation", "active"),
                ("report_generation", "complete"),
                ("complete", "complete"),
            ],
        )
        for step in (
            "image_preprocessing",
            "feature_extraction",
            "transformer_encoding",
            "latent_representation",
            "cnn_generation",
            "csv_generated",
            "cscan_generated",
        ):
            step_statuses = [status for event_step, status in statuses if event_step == step]
            self.assertEqual(step_statuses, ["active", "complete"], step)


if __name__ == "__main__":
    unittest.main()
