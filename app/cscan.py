"""Convert generated inspection CSV data into a portable C-scan PNG."""

from __future__ import annotations

import csv
import json
import struct
import zlib
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageDraw, ImageFont


class Grid(NamedTuple):
    xs: list[float]
    ys: list[float]
    matrix: list[list[float]]
    label: str


def _select_channel_key(rows: list[dict[str, str]], *, channel: str | None = None) -> str:
    if not rows:
        raise ValueError("generated inspection CSV is empty")
    if channel is not None:
        requested = str(channel).strip().lower()
        if requested in {"db", "dB"}:
            if "dB" in rows[0]:
                return "dB"
            raise ValueError("CSV does not contain a dB channel")
        if requested in {"mv", "mV"}:
            if "mV" in rows[0]:
                return "mV"
            raise ValueError("CSV does not contain an mV channel")
        if requested in {"signal", "sig"}:
            if "signal" in rows[0]:
                return "signal"
            raise ValueError("CSV does not contain a signal channel")
        raise ValueError(f"unsupported C-scan channel: {channel!r}")
    for candidate in ("dB", "mV", "signal"):
        if candidate in rows[0]:
            return candidate
    raise ValueError("CSV must contain one of: signal, dB, or mV columns")


def load_signal_csv(path: Path, *, channel: str | None = None) -> tuple[list[float], list[float], list[list[float]]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError("generated inspection CSV is empty")
    required = {"x_mm", "y_mm"}
    if not required.issubset(rows[0]):
        raise ValueError(f"CSV must contain {sorted(required)} columns")

    value_key = _select_channel_key(rows, channel=channel)
    xs = sorted({float(row["x_mm"]) for row in rows})
    ys = sorted({float(row["y_mm"]) for row in rows})
    x_index = {value: index for index, value in enumerate(xs)}
    y_index = {value: index for index, value in enumerate(ys)}
    matrix = [[0.0 for _ in xs] for _ in ys]
    for row in rows:
        matrix[y_index[float(row["y_mm"]) ]][x_index[float(row["x_mm"]) ] ] = float(
            row[value_key]
        )
    return xs, ys, matrix


def load_measurement_csv(path: Path) -> Grid:
    """Load the native ultrasonic CSV format with millimetre row/column headers."""
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.reader(source))
    if len(rows) < 2 or len(rows[0]) < 2:
        raise ValueError("measurement CSV must contain coordinate headers and data")
    try:
        xs = [float(value.strip().split()[0]) for value in rows[0][1:]]
        ys = [float(row[0].strip().split()[0]) for row in rows[1:]]
        matrix = [
            [float(value) for value in row[1:]]
            for row in rows[1:]
        ]
    except (IndexError, ValueError) as error:
        raise ValueError("measurement CSV contains non-numeric grid values") from error
    if len(matrix) != len(ys) or any(len(row) != len(xs) for row in matrix):
        raise ValueError("measurement CSV has inconsistent row lengths")
    label = "G1.Pk2Pk." + ("mV" if ".mV(" in path.name else "dB")
    return Grid(xs, ys, matrix, label)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(
        ">I", zlib.crc32(kind + data) & 0xFFFFFFFF
    )


def _jet(value: float) -> tuple[int, int, int]:
    value = max(0.0, min(1.0, value))
    red = max(0.0, min(1.0, 1.5 - abs(4.0 * value - 3.0)))
    green = max(0.0, min(1.0, 1.5 - abs(4.0 * value - 2.0)))
    blue = max(0.0, min(1.0, 1.5 - abs(4.0 * value - 1.0)))
    return round(red * 255), round(green * 255), round(blue * 255)


def write_png(matrix: list[list[float]], path: Path) -> None:
    height = len(matrix)
    width = len(matrix[0])
    values = [value for row in matrix for value in row]
    low, high = min(values), max(values)
    scale = 1.0 / (high - low) if high > low else 1.0
    raw = bytearray()
    for row in matrix:
        raw.append(0)
        for value in row:
            ratio = max(0.0, min(1.0, (value - low) * scale))
            raw.extend(_jet(ratio))
    payload = b"\x89PNG\r\n\x1a\n"
    payload += _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    payload += _chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    payload += _chunk(b"IEND", b"")
    path.write_bytes(payload)


def write_heatmap(grid: Grid, path: Path) -> dict[str, object]:
    """Render a native inspection grid with axes, title, and a measurement colorbar."""
    font = ImageFont.load_default()
    width = max(360, len(grid.xs) * 6 + 90)
    plot_width = width - 78
    plot_height = max(520, round(plot_width * len(grid.ys) / len(grid.xs)))
    height = plot_height + 112
    image = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(image)
    left, top = 42, 22
    right, bottom = left + plot_width, top + plot_height
    values = [value for row in grid.matrix for value in row]
    low, high = min(values), max(values)
    scale = 1.0 / (high - low) if high > low else 1.0
    for row_index, row in enumerate(grid.matrix):
        y0 = top + round(row_index * plot_height / len(grid.ys))
        y1 = top + round((row_index + 1) * plot_height / len(grid.ys))
        for col_index, value in enumerate(row):
            x0 = left + round(col_index * plot_width / len(grid.xs))
            x1 = left + round((col_index + 1) * plot_width / len(grid.xs))
            draw.rectangle((x0, y0, x1, y1), fill=_jet((value - low) * scale))
    draw.rectangle((left, top, right, bottom), outline=(25, 25, 25))
    for index in range(0, 6):
        fraction = index / 5
        x = round(left + fraction * plot_width)
        y = bottom + 2
        value = grid.xs[0] + fraction * (grid.xs[-1] - grid.xs[0])
        draw.line((x, bottom, x, bottom + 4), fill=(25, 25, 25))
        draw.text((x - 8, bottom + 6), f"{value:g}", fill=(25, 25, 25), font=font)
    for index in range(0, 6):
        fraction = index / 5
        y = round(top + fraction * plot_height)
        value = grid.ys[0] + fraction * (grid.ys[-1] - grid.ys[0])
        draw.line((left - 4, y, left, y), fill=(25, 25, 25))
        draw.text((left - 34, y - 5), f"{value:g}", fill=(25, 25, 25), font=font)
    draw.text((right + 8, top + plot_height // 2), "mm", fill=(25, 25, 25), font=font)
    title = grid.label
    draw.text((width // 2 - len(title) * 3, bottom + 22), title, fill=(25, 25, 25), font=font)
    bar_left, bar_top, bar_right, bar_bottom = left + 15, bottom + 42, right - 15, bottom + 58
    for x in range(bar_left, bar_right):
        draw.line(
            (x, bar_top, x, bar_bottom),
            fill=_jet((x - bar_left) / max(1, bar_right - bar_left - 1)),
        )
    draw.rectangle((bar_left, bar_top, bar_right, bar_bottom), outline=(25, 25, 25))
    draw.text((bar_left, bar_bottom + 4), f"{low:.4g}", fill=(25, 25, 25), font=font)
    draw.text((bar_right - 35, bar_bottom + 4), f"{high:.4g}", fill=(25, 25, 25), font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return {
        "path": path.as_posix(),
        "width": len(grid.xs),
        "height": len(grid.ys),
        "x_min_mm": grid.xs[0],
        "x_max_mm": grid.xs[-1],
        "y_min_mm": grid.ys[0],
        "y_max_mm": grid.ys[-1],
        "value_min": low,
        "value_max": high,
        "channel": grid.label,
    }


def generate_cscan(csv_path: Path, output_path: Path, *, channel: str | None = None) -> dict[str, object]:
    with csv_path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError("generated inspection CSV is empty")
    selected_channel = _select_channel_key(rows, channel=channel)
    x_values, y_values, matrix = load_signal_csv(csv_path, channel=selected_channel)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_png(matrix, output_path)
    metadata_path = output_path.with_suffix(".json")
    metadata = {
        "source_csv": csv_path.as_posix(),
        "output_png": output_path.as_posix(),
        "channel": selected_channel,
        "width": len(x_values),
        "height": len(y_values),
        "x_min_mm": x_values[0],
        "x_max_mm": x_values[-1],
        "y_min_mm": y_values[0],
        "y_max_mm": y_values[-1],
        "value_min": min(float(value) for row in matrix for value in row),
        "value_max": max(float(value) for row in matrix for value in row),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "path": output_path.as_posix(),
        "metadata_path": metadata_path.as_posix(),
        "width": len(x_values),
        "height": len(y_values),
        "x_min_mm": x_values[0],
        "x_max_mm": x_values[-1],
        "y_min_mm": y_values[0],
        "y_max_mm": y_values[-1],
        "channel": selected_channel,
    }
