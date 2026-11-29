import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from backend.api.routes import ROOT
from backend.cscan.cscan_generator import generate_cscan
from backend.reports.inspection_report import (
    InspectionReportError,
    create_inspection_package,
    generate_inspection_report,
)


class InspectionReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.storage = ROOT / "outputs" / "inspections"
        self.storage.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=self.storage)
        self.directory = Path(self.temporary.name)
        self.surface_path = self.directory / "surface.png"
        Image.new("RGB", (32, 24), "#667788").save(self.surface_path)
        self.csv_path = self.directory / "prediction.csv"
        self.csv_path.write_text(
            "x_mm,y_mm,dB,mV\n"
            "0,10,-50,3\n"
            "1,10,-51,4\n"
            "0,11,-52,5\n"
            "1,11,-53,6\n",
            encoding="utf-8",
        )
        self.cscan_path = self.directory / "scan.png"
        self.cscan_metadata = generate_cscan(self.csv_path, self.cscan_path)
        self.metadata = {
            "inspection_id": "a" * 32,
            "report_id": "RPT-TEST",
            "created_at": "2026-11-29T00:00:00Z",
            "completed_at": "2026-11-29T00:01:00Z",
            "component_id": "DEMO-1",
            "parameters": {
                "material": "CFRP",
                "thickness_mm": 2.5,
                "layup": "0/90",
                "plies": 4,
            },
            "inspection_depth_mm": None,
            "model_parameter_mode": "unknown",
            "parameter_limitation": "Inputs recorded but unused.",
            "model": {
                "architecture": "ResNet18 > Transformer Encoder > CNN Generator",
                "layers": 3,
                "d_model": 128,
                "heads": 4,
                "checkpoint": "models/checkpoint.pt",
                "fold": 0,
                "epoch": 7,
            },
            "cscan": self.cscan_metadata,
            "assets": {
                name: path.relative_to(ROOT).as_posix()
                for name, path in (
                    ("surface", self.surface_path),
                    ("csv", self.csv_path),
                    ("cscan", self.cscan_path),
                )
            },
            "report": {"status": "pending", "error": None},
        }

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_pdf_is_generated_from_saved_inspection_assets(self) -> None:
        report_path = generate_inspection_report(self.directory, self.metadata)
        self.assertTrue(report_path.is_file())
        self.assertTrue(report_path.read_bytes().startswith(b"%PDF-"))
        self.assertGreater(report_path.stat().st_size, 1000)
        self.assertIn("report_generated_at", self.metadata)

    def test_package_contains_report_csv_scan_surface_and_metadata(self) -> None:
        report_path = generate_inspection_report(self.directory, self.metadata)
        (self.directory / "metadata.json").write_text(
            json.dumps(self.metadata),
            encoding="utf-8",
        )
        package_path = create_inspection_package(self.directory, self.metadata)
        with zipfile.ZipFile(package_path) as package:
            names = set(package.namelist())
        self.assertEqual(
            names,
            {
                "inspection_report.pdf",
                "surface.png",
                "generated_csv.csv",
                "generated_cscan.png",
                "inspection_metadata.json",
                "cscan_metadata.json",
            },
        )
        self.assertTrue(report_path.is_file())

    def test_package_requires_report_to_exist(self) -> None:
        with self.assertRaisesRegex(InspectionReportError, "PDF report is not available"):
            create_inspection_package(self.directory, self.metadata)


if __name__ == "__main__":
    unittest.main()
