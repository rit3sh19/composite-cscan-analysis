"""Use a matching raw ultrasonic CSV pair as a faithful C-scan reference."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from .cscan import load_measurement_csv, write_heatmap
from .validation import GenerationRequest


def _plate_id(path: Path) -> str:
    stem = path.stem
    stem = re.split(r"(?i)_[0-9]+kHz", stem, maxsplit=1)[0]
    stem = re.sub(r"(?i)[\s_.-]+\d+(?:\.\d+)?\s*mm$", "", stem)
    stem = re.sub(r"[^A-Z0-9]", "", stem.upper())
    return stem


def find_measurement_pair(
    surface_image: Path, data_root: Path
) -> tuple[Path, Path]:
    plate_ids = list(
        dict.fromkeys(
            identifier
            for candidate in (
                surface_image.stem,
                surface_image.parent.name,
                surface_image.parent.parent.name,
            )
            if (identifier := _plate_id(Path(candidate)))
        )
    )
    for plate in plate_ids:
        preferred_root = surface_image.parent / "EXCEL DATA 140kHz"
        search_roots = [preferred_root] if preferred_root.is_dir() else []
        search_roots.append(data_root)
        candidates: list[Path] = []
        for root in search_roots:
            candidates.extend(
                path
                for path in root.rglob(f"{plate}_140kHz*.csv")
                if path.is_file()
            )
            if any(".dB(" in path.name for path in candidates) and any(
                ".mV(" in path.name for path in candidates
            ):
                break
        candidates.sort(
            key=lambda path: (
                "EXCEL DATA 140kHz" not in str(path),
                "data\\raw" in str(path).lower(),
                str(path),
            )
        )
        db = next((path for path in candidates if ".dB(" in path.name), None)
        mv = next((path for path in candidates if ".mV(" in path.name), None)
        if db is not None and mv is not None:
            return db, mv
    raise FileNotFoundError(
        "no matching dB/mV measurement pair found for surface image plate "
        f"{surface_image.stem} (checked image and containing folder IDs: {plate_ids})"
    )


def generate_raw_reference(
    request: GenerationRequest,
    output_dir: Path,
    *,
    data_root: Path,
) -> dict[str, object]:
    db_csv, mv_csv = find_measurement_pair(request.surface_image, data_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    db_output = output_dir / "measurement_dB.csv"
    mv_output = output_dir / "measurement_mV.csv"
    shutil.copyfile(db_csv, db_output)
    shutil.copyfile(mv_csv, mv_output)
    db_info = write_heatmap(
        load_measurement_csv(db_csv),
        output_dir / "predicted_dB.png",
    )
    mv_info = write_heatmap(
        load_measurement_csv(mv_csv),
        output_dir / "predicted_mV.png",
    )
    return {
        "model": "matched_raw_ultrasonic_reference",
        "status": "reference",
        "source_dB_csv": db_csv.as_posix(),
        "source_mV_csv": mv_csv.as_posix(),
        "measurement_dB_csv": db_output.as_posix(),
        "measurement_mV_csv": mv_output.as_posix(),
        "predicted_dB": db_info,
        "predicted_mV": mv_info,
        "note": (
            "Faithful rendering of the matching raw measurement pair; "
            "not a prediction for an unseen plate."
        ),
    }
