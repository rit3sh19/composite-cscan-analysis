import csv
import tempfile
import unittest
from pathlib import Path

from stages.data_pipeline import ProcessingPipeline


class DataPipelineTests(unittest.TestCase):
    def test_processing_pipeline_runs_all_data_stages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plate_dir = root / "sample_plate"
            plate_dir.mkdir()
            (plate_dir / "plate.png").write_bytes(b"fake-image")
            csv_rows = [
                ["", "0 mm", "1 mm"],
                ["0 mm", "1.0", "2.0"],
                ["1 mm", "3.0", "4.0"],
            ]
            db_path = plate_dir / "SAMPLE_PLATE_140kHz_Gain_80_PRF_100_B_1_G1.Pk2Pk.dB(G1.Pk2Pk.dB)_All-Data.csv"
            mv_path = plate_dir / "SAMPLE_PLATE_140kHz_Gain_80_PRF_100_B_1_G1.Pk2Pk.mV(G1.Pk2Pk.mV)_All-Data.csv"
            db_path.write_text("\n".join(",".join(row) for row in csv_rows), encoding="utf-8")
            mv_path.write_text("\n".join(",".join(row) for row in csv_rows), encoding="utf-8")

            output_dir = root / "outputs" / "stages"
            pipeline = ProcessingPipeline(root, output_dir)
            results = pipeline.run()

            self.assertEqual(len(results), 5)
            self.assertTrue((output_dir / "plate_inventory.csv").is_file())
            self.assertTrue((output_dir / "data_validation_report.json").is_file())
            self.assertTrue((output_dir / "plate_metadata.json").is_file())
            self.assertTrue((output_dir / "training_manifest.json").is_file())
            self.assertTrue((output_dir / "plate_features.json").is_file())
            self.assertTrue(all(item.success for item in results))

    def test_stage_metadata_emits_plate_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plate_dir = root / "sample_plate"
            plate_dir.mkdir()
            (plate_dir / "plate.png").write_bytes(b"fake-image")
            db_path = plate_dir / "SAMPLE_PLATE_140kHz_Gain_80_PRF_100_B_1_G1.Pk2Pk.dB(G1.Pk2Pk.dB)_All-Data.csv"
            mv_path = plate_dir / "SAMPLE_PLATE_140kHz_Gain_80_PRF_100_B_1_G1.Pk2Pk.mV(G1.Pk2Pk.mV)_All-Data.csv"
            for path in (db_path, mv_path):
                path.write_text(
                    "\n".join(
                        [
                            ",0 mm,1 mm",
                            "0 mm,1.0,2.0",
                            "1 mm,3.0,4.0",
                        ]
                    ),
                    encoding="utf-8",
                )
            output_dir = root / "outputs" / "stages"
            results = ProcessingPipeline(root, output_dir).run()
            validation = results[1].metadata
            self.assertEqual(validation["valid_records"], 1)
            metadata = results[2].metadata
            self.assertEqual(metadata["records"], 1)
            training = results[3].metadata
            self.assertEqual(training["records"], 1)
            features = results[4].metadata
            self.assertEqual(features["records"], 1)


if __name__ == "__main__":
    unittest.main()
