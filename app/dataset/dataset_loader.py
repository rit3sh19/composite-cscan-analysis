"""Load mapped real plate records without mixing augmented or synthetic data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from app.preprocessing.image_processor import preprocess_surface_image


@dataclass(frozen=True)
class MappedPlate:
    plate_id: str
    source: str
    surface_image: Path | None
    db_csv: Path | None
    mv_csv: Path | None


class PlateDataset:
    def __init__(self, mapping_json: Path) -> None:
        mapping_json = Path(mapping_json)
        if not mapping_json.is_file():
            raise FileNotFoundError(mapping_json)
        payload = json.loads(mapping_json.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("mapping JSON must contain a list")

        self.plates: list[MappedPlate] = []
        for entry in payload:
            if entry.get("status") != "candidate_pair":
                continue
            surfaces = entry.get("surface_images", [])
            db_files = entry.get("dB_csv_candidates", [])
            mv_files = entry.get("mV_csv_candidates", [])
            surface = Path(surfaces[0]) if len(surfaces) == 1 else None
            db_csv = Path(db_files[0]) if len(db_files) == 1 else None
            mv_csv = Path(mv_files[0]) if len(mv_files) == 1 else None
            self.plates.append(
                MappedPlate(
                    plate_id=entry["plate_id"],
                    source="real",
                    surface_image=surface,
                    db_csv=db_csv,
                    mv_csv=mv_csv,
                )
            )

    def __len__(self) -> int:
        return len(self.plates)

    def load_surface(self, index: int, size: tuple[int, int] = (224, 224)):
        plate = self.plates[index]
        if plate.surface_image is None:
            raise FileNotFoundError(f"mapped plate {plate.plate_id} has no unique surface image")
        return preprocess_surface_image(plate.surface_image, size=size)
