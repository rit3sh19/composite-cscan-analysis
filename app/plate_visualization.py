"""Reusable plate-scene payload for a web-based 3D inspection view."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _as_path(value: Any) -> Path | None:
    if value is None:
        return None
    if isinstance(value, Path):
        return value
    if isinstance(value, str):
        text = value.strip()
        return Path(text) if text else None
    return None


def _normalize_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"inspection CSV is empty: {path}")
    if "x_mm" not in rows[0] or "y_mm" not in rows[0]:
        raise ValueError(f"inspection CSV must contain x_mm and y_mm columns: {path}")
    return rows


def load_inspection_grid(csv_path: Path | str) -> dict[str, Any]:
    path = Path(csv_path)
    rows = _normalize_rows(path)
    fields = set(rows[0].keys())
    channel = None
    for candidate in ("dB", "mV", "signal"):
        if candidate in fields:
            channel = candidate
            break
    if channel is None:
        raise ValueError(f"inspection CSV does not contain a supported measurement channel: {path}")
    xs = sorted({float(row["x_mm"]) for row in rows})
    ys = sorted({float(row["y_mm"]) for row in rows})
    x_index = {value: index for index, value in enumerate(xs)}
    y_index = {value: index for index, value in enumerate(ys)}
    matrix = [[0.0 for _ in xs] for _ in ys]
    for entry in rows:
        x_value = float(entry["x_mm"])
        y_value = float(entry["y_mm"])
        matrix[y_index[y_value]][x_index[x_value]] = float(entry[channel])
    return {
        "channel": channel,
        "x_mm": xs,
        "y_mm": ys,
        "matrix": matrix,
        "units": "dB" if channel == "dB" else "mV" if channel == "mV" else "arbitrary",
        "label": channel,
    }


def build_plate_visualization(
    inspection_data: Path | str | dict[str, Any] | None,
    cscan_grid: Path | str | dict[str, Any] | None = None,
    *,
    geometry: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    mode: str = "mode_b",
) -> dict[str, Any]:
    """Prepare a consistent plate scene payload for the interactive 3D viewer.

    The result is a presentation-layer map of a generated inspection CSV onto a
    nominal plate surface. It is intentionally not a claim of physically verified
    internal structure or confirmed defect depth.
    """
    if inspection_data is None:
        raise ValueError("inspection_data is required")

    if isinstance(inspection_data, dict):
        grid_data = inspection_data
    else:
        grid_data = load_inspection_grid(inspection_data)

    selected_channel = str(grid_data.get("channel") or "dB")
    x_values = list(grid_data.get("x_mm") or [])
    y_values = list(grid_data.get("y_mm") or [])
    z_values = grid_data.get("matrix") or []
    if not x_values or not y_values or not z_values:
        raise ValueError("inspection_data does not contain a valid grid")

    nominal_x = [float(x) for x in x_values]
    nominal_y = [float(y) for y in y_values]
    nominal_z = [list(map(float, row)) for row in z_values]

    plate_geometry: dict[str, Any] = {
        "mode": mode or "mode_b",
        "label": "Nominal plate response surface",
        "surface_plane": {
            "x": [min(nominal_x), max(nominal_x)],
            "y": [min(nominal_y), max(nominal_y)],
            "z": [[0.0, 0.0], [0.0, 0.0]],
        },
    }
    if isinstance(geometry, dict):
        plate_geometry = {**plate_geometry, **geometry}
        if geometry.get("mode"):
            plate_geometry["mode"] = str(geometry["mode"])

    value_units = str(grid_data.get("units") or "arbitrary")
    payload = {
        "mode": plate_geometry.get("mode") or mode or "mode_b",
        "channel": selected_channel,
        "units": value_units,
        "value_label": f"Predicted {selected_channel}",
        "response_surface": {
            "x": nominal_x,
            "y": nominal_y,
            "z": nominal_z,
            "hover_template": "X=%{x:.1f} mm<br>Y=%{y:.1f} mm<br>" + f"{selected_channel}=%{{z:.3f}} {value_units}<extra></extra>",
        },
        "plate": plate_geometry,
        "metadata": {
            "prediction_status": "model_generated",
            "source": "generated inspection CSV",
            "notes": "The scene shows the predicted response mapped to the plate coordinate grid; it is not a verified physical defect map.",
            "mode": plate_geometry.get("mode") or mode or "mode_b",
        },
    }
    if metadata:
        payload["metadata"].update(metadata)
    if cscan_grid is not None:
        if isinstance(cscan_grid, dict):
            payload["cscan"] = cscan_grid
        else:
            path = _as_path(cscan_grid)
            if path and path.exists():
                payload["cscan"] = {"path": str(path), "kind": "image"}
            else:
                payload["cscan"] = {"path": str(cscan_grid), "kind": "image"}
    return payload


def export_plate_visualization(
    csv_path: Path | str,
    output_path: Path | str,
    *,
    geometry: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    mode: str = "mode_b",
) -> dict[str, Any]:
    """Load a generated inspection CSV and write a JSON visualization payload."""
    payload = build_plate_visualization(
        csv_path,
        geometry=geometry,
        metadata=metadata,
        mode=mode,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
