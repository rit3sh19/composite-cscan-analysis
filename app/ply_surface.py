"""Analyze point-cloud surface shape and project it through PLY texture UVs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


_PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def _parse_ply(
    path: Path,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, str | None, float | None]:
    data = path.read_bytes()
    marker = data.find(b"end_header")
    if marker < 0:
        raise ValueError(f"PLY header is missing end_header: {path}")
    header_end = marker + len(b"end_header")
    if data[header_end : header_end + 2] == b"\r\n":
        body_start = header_end + 2
    elif data[header_end : header_end + 1] in (b"\r", b"\n"):
        body_start = header_end + 1
    else:
        raise ValueError("PLY end_header must be followed by a newline")

    try:
        header = data[:header_end].decode("ascii")
    except UnicodeDecodeError as error:
        raise ValueError("PLY header must be ASCII") from error
    lines = [line.strip().split() for line in header.splitlines()]
    format_line = next((line for line in lines if line and line[0] == "format"), None)
    if not format_line or len(format_line) < 3:
        raise ValueError("PLY header has no supported format declaration")
    format_name = format_line[1]
    if format_name not in {"binary_little_endian", "binary_big_endian", "ascii"}:
        raise ValueError(f"unsupported PLY format: {format_name}")
    endian = "<" if format_name == "binary_little_endian" else ">"

    elements: list[dict[str, Any]] = []
    texture_file: str | None = None
    current_element: dict[str, Any] | None = None
    for line in lines:
        if not line:
            continue
        if line[0] == "comment" and len(line) >= 3 and line[1].lower() == "texturefile":
            texture_file = " ".join(line[2:])
        elif line[0] == "element" and len(line) == 3:
            current_element = {
                "name": line[1],
                "count": int(line[2]),
                "properties": [],
            }
            elements.append(current_element)
        elif line[0] == "property" and current_element is not None:
            if len(line) == 3:
                current_element["properties"].append(("scalar", line[1], line[2]))
            elif len(line) == 5 and line[1] == "list":
                current_element["properties"].append(
                    ("list", line[2], line[3], line[4])
                )
            else:
                raise ValueError(f"invalid PLY property declaration: {' '.join(line)}")

    if not elements or elements[0]["name"] != "vertex":
        raise ValueError("PLY must store vertex records before other elements")
    vertex_element = elements[0]
    vertex_properties = vertex_element["properties"]
    if any(prop[0] != "scalar" for prop in vertex_properties):
        raise ValueError("list-valued vertex properties are not supported")

    if format_name == "ascii":
        rows: list[list[float]] = []
        body = data[body_start:].decode("ascii").splitlines()
        for line in body[: vertex_element["count"]]:
            values = [float(value) for value in line.split()]
            if len(values) != len(vertex_properties):
                raise ValueError("PLY vertex row has an inconsistent number of values")
            rows.append(values)
        if len(rows) != vertex_element["count"]:
            raise ValueError("PLY contains fewer vertex rows than declared")
        names = [prop[2] for prop in vertex_properties]
        vertices = np.asarray(rows, dtype=np.float64)
        vertex_columns = {name: vertices[:, index] for index, name in enumerate(names)}
        offset = 0
    else:
        dtype_fields: list[tuple[str, str]] = []
        for _, type_name, property_name in vertex_properties:
            if type_name not in _PLY_TYPES:
                raise ValueError(f"unsupported PLY scalar type: {type_name}")
            dtype_fields.append((property_name, endian + _PLY_TYPES[type_name]))
        vertex_dtype = np.dtype(dtype_fields)
        vertex_count = vertex_element["count"]
        vertex_bytes = vertex_count * vertex_dtype.itemsize
        vertex_data = data[body_start : body_start + vertex_bytes]
        if len(vertex_data) != vertex_bytes:
            raise ValueError("PLY file is truncated in its vertex data")
        vertices = np.frombuffer(vertex_data, dtype=vertex_dtype, count=vertex_count)
        vertex_columns = {name: vertices[name] for name in vertices.dtype.names or ()}
        offset = body_start + vertex_bytes

    if not {"x", "y", "z"}.issubset(vertex_columns):
        raise ValueError("PLY vertices must provide x, y, and z properties")
    xyz = np.column_stack(
        (vertex_columns["x"], vertex_columns["y"], vertex_columns["z"])
    ).astype(np.float64)
    if not np.isfinite(xyz).all():
        raise ValueError("PLY vertex coordinates contain NaN or infinite values")
    normal_z = (
        float(np.median(vertex_columns["nz"]))
        if "nz" in vertex_columns
        else None
    )

    face_element = next((item for item in elements if item["name"] == "face"), None)
    if face_element is None or format_name == "ascii":
        return xyz, None, None, texture_file, normal_z

    face_properties = face_element["properties"]
    list_properties = [prop for prop in face_properties if prop[0] == "list"]
    index_property = next(
        (prop for prop in list_properties if prop[3] in {"vertex_indices", "vertex_index"}),
        None,
    )
    uv_property = next(
        (prop for prop in list_properties if prop[3].lower() in {"texcoord", "texcoords", "texture_coordinates"}),
        None,
    )
    if index_property is None or uv_property is None:
        return xyz, None, None, texture_file, normal_z

    faces = np.empty((face_element["count"], 3), dtype=np.int32)
    face_uvs = np.empty((face_element["count"], 3, 2), dtype=np.float32)
    for face_index in range(face_element["count"]):
        indices: tuple[int, ...] | None = None
        uv_values: tuple[float, ...] | None = None
        for prop in face_properties:
            if prop[0] == "scalar":
                type_name, property_name = prop[1], prop[2]
                if type_name not in _PLY_TYPES:
                    raise ValueError(f"unsupported PLY face scalar type: {type_name}")
                scalar_dtype = np.dtype(endian + _PLY_TYPES[type_name])
                offset += scalar_dtype.itemsize
            else:
                count_type, item_type, property_name = prop[1], prop[2], prop[3]
                if count_type not in _PLY_TYPES or item_type not in _PLY_TYPES:
                    raise ValueError("unsupported PLY face list type")
                count_dtype = np.dtype(endian + _PLY_TYPES[count_type])
                if offset + count_dtype.itemsize > len(data):
                    raise ValueError("PLY file is truncated in its face data")
                count = int(np.frombuffer(data, dtype=count_dtype, count=1, offset=offset)[0])
                offset += count_dtype.itemsize
                value_dtype = np.dtype(endian + _PLY_TYPES[item_type])
                value_bytes = count * value_dtype.itemsize
                if offset + value_bytes > len(data):
                    raise ValueError("PLY file is truncated in a face property list")
                values = np.frombuffer(
                    data, dtype=value_dtype, count=count, offset=offset
                )
                offset += value_bytes
                if property_name == index_property[3]:
                    indices = tuple(int(value) for value in values)
                elif property_name == uv_property[3]:
                    uv_values = tuple(float(value) for value in values)
        if indices is None or uv_values is None:
            raise ValueError("PLY face lacks vertex indices or texture coordinates")
        if len(indices) != 3 or len(uv_values) != 6:
            raise ValueError("textured PLY projection currently requires triangle faces")
        if min(indices) < 0 or max(indices) >= len(xyz):
            raise ValueError("PLY face references an invalid vertex index")
        if not np.isfinite(uv_values).all() or min(uv_values) < -0.01 or max(uv_values) > 1.01:
            raise ValueError("PLY texture coordinates must be finite and normalized to [0, 1]")
        faces[face_index] = indices
        face_uvs[face_index] = np.asarray(uv_values, dtype=np.float32).reshape(3, 2)

    return xyz, faces, face_uvs, texture_file, normal_z


def _fit_reference_surface(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    x, y, z = xyz.T
    x_center, y_center = float(np.mean(x)), float(np.mean(y))
    x_scale, y_scale = max(float(np.std(x)), 1e-8), max(float(np.std(y)), 1e-8)
    u, v = (x - x_center) / x_scale, (y - y_center) / y_scale
    design = np.column_stack((np.ones(len(x)), u, v, u * u, u * v, v * v))
    inliers = np.ones(len(z), dtype=bool)
    for _ in range(6):
        coefficients = np.linalg.lstsq(design[inliers], z[inliers], rcond=None)[0]
        residuals = z - design @ coefficients
        center = float(np.median(residuals[inliers]))
        mad = float(np.median(np.abs(residuals[inliers] - center)))
        cutoff = max(3.5 * 1.4826 * mad, 1e-6)
        next_inliers = np.abs(residuals - center) <= cutoff
        if int(next_inliers.sum()) < max(6, len(z) // 2):
            break
        if np.array_equal(next_inliers, inliers):
            break
        inliers = next_inliers
    coefficients = np.linalg.lstsq(design[inliers], z[inliers], rcond=None)[0]
    residuals = z - design @ coefficients
    residual_median = float(np.median(residuals[inliers]))
    robust_scale = max(
        1.4826 * float(np.median(np.abs(residuals[inliers] - residual_median))),
        1e-8,
    )
    return residuals, inliers, robust_scale


def _project_to_texture(
    residuals: np.ndarray,
    faces: np.ndarray,
    face_uvs: np.ndarray,
    image_size: tuple[int, int],
    robust_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    width, height = image_size
    residual_limit = max(
        float(np.percentile(np.abs(residuals), 99.99)),
        robust_scale * 4.0,
        1e-8,
    )
    encoded_residuals = np.rint(
        np.clip(
            (np.mean(residuals[faces], axis=1) / residual_limit + 1.0) * 32767.5,
            0,
            65535,
        )
    ).astype(np.uint16)
    residual_canvas = Image.new("I", image_size)
    occupancy_canvas = Image.new("L", image_size)
    residual_draw = ImageDraw.Draw(residual_canvas)
    occupancy_draw = ImageDraw.Draw(occupancy_canvas)
    x_pixels = np.rint(face_uvs[:, :, 0] * (width - 1)).astype(np.int32)
    y_pixels = np.rint((1.0 - face_uvs[:, :, 1]) * (height - 1)).astype(np.int32)
    for index in range(len(faces)):
        points = [
            (int(x_pixels[index, corner]), int(y_pixels[index, corner]))
            for corner in range(3)
        ]
        residual_draw.polygon(points, fill=int(encoded_residuals[index]))
        occupancy_draw.polygon(points, fill=255)

    encoded_map = np.asarray(residual_canvas, dtype=np.float32)
    occupancy = np.asarray(occupancy_canvas, dtype=np.uint8)
    projected = ((encoded_map / 65535.0) * 2.0 - 1.0) * residual_limit
    projected = projected.astype(np.float32)
    projected[occupancy == 0] = np.nan
    return projected, occupancy


def _residual_heatmap(values: np.ndarray) -> Image.Image:
    finite = values[np.isfinite(values)]
    low, high = np.percentile(finite, [2, 98])
    scale = max(float(high - low), 1e-8)
    normalized = np.clip((values - low) / scale, 0.0, 1.0)
    valid = np.isfinite(values)
    image = np.full((*values.shape, 3), 255, dtype=np.uint8)
    image[..., 0] = np.where(valid, np.clip(normalized * 2, 0, 1) * 255, 255)
    image[..., 1] = np.where(
        valid, np.clip(1 - np.abs(normalized - 0.5) * 2, 0, 1) * 220, 255
    )
    image[..., 2] = np.where(valid, np.clip((1 - normalized) * 2, 0, 1) * 255, 255)
    return Image.fromarray(image)


def _surface_residual_grid(
    xyz: np.ndarray, residuals: np.ndarray
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    bounds = (
        float(np.percentile(xyz[:, 0], 1)),
        float(np.percentile(xyz[:, 1], 1)),
        float(np.percentile(xyz[:, 0], 99)),
        float(np.percentile(xyz[:, 1], 99)),
    )
    grid_size = min(
        256,
        max(32, min(len(np.unique(xyz[:, 0])), len(np.unique(xyz[:, 1])))),
    )
    x_span = max(bounds[2] - bounds[0], 1e-12)
    y_span = max(bounds[3] - bounds[1], 1e-12)
    columns = np.clip(
        ((xyz[:, 0] - bounds[0]) / x_span * grid_size).astype(np.int32),
        0,
        grid_size - 1,
    )
    rows = np.clip(
        ((bounds[3] - xyz[:, 1]) / y_span * grid_size).astype(np.int32),
        0,
        grid_size - 1,
    )
    cell_ids = rows * grid_size + columns
    order = np.argsort(cell_ids)
    sorted_ids = cell_ids[order]
    unique_ids, starts, counts = np.unique(
        sorted_ids, return_index=True, return_counts=True
    )
    sorted_residuals = residuals[order]
    lower = starts + (counts - 1) // 2
    upper = starts + counts // 2
    medians = (sorted_residuals[lower] + sorted_residuals[upper]) * 0.5
    grid = np.full(grid_size * grid_size, np.nan, dtype=np.float32)
    occupancy = np.zeros(grid_size * grid_size, dtype=np.uint16)
    grid[unique_ids] = medians.astype(np.float32)
    occupancy[unique_ids] = np.minimum(counts, np.iinfo(np.uint16).max)
    return grid.reshape(grid_size, grid_size), occupancy.reshape(grid_size, grid_size), bounds


def _select_surface_regions(
    grid: np.ndarray,
    occupancy: np.ndarray,
    bounds: tuple[float, float, float, float],
    robust_scale: float,
    max_candidates: int,
    *,
    normal_z: float | None,
) -> list[dict[str, Any]]:
    height, width = grid.shape
    window = max(4, round(min(height, width) * 0.1))
    step = max(2, window // 2)
    occupied = occupancy > 0
    values = grid[occupied]
    median = float(np.median(values))
    grid_scale = 1.4826 * float(np.median(np.abs(values - median)))
    scale = max(grid_scale, robust_scale * 0.5, 1e-8)
    oriented = normal_z is not None and abs(normal_z) >= 0.25
    if oriented:
        grid = grid * (1.0 if normal_z > 0 else -1.0)
    standardized = grid / scale
    candidates: list[tuple[float, int, int, int, int, int, float, float]] = []
    minimum_coverage = 0.8
    minimum_tail = 2.5

    for top in range(0, max(1, height - window + 1), step):
        bottom = min(height, top + window)
        for left in range(0, max(1, width - window + 1), step):
            right = min(width, left + window)
            cell_mask = occupied[top:bottom, left:right]
            count = int(cell_mask.sum())
            area = (bottom - top) * (right - left)
            if count < area * minimum_coverage:
                continue
            local_z = standardized[top:bottom, left:right][cell_mask]
            local_residuals = grid[top:bottom, left:right][cell_mask]
            tail_mask = local_z < -minimum_tail if oriented else np.abs(local_z) > minimum_tail
            tail_count = int(tail_mask.sum())
            if tail_count < max(3, int(area * 0.05)):
                continue
            tail_residuals = local_residuals[tail_mask]
            median_standardized = float(np.median(local_z))
            if oriented and median_standardized > -1.0:
                continue
            if not oriented and abs(median_standardized) < 1.0:
                continue
            tail_strength = float(np.median(np.abs(local_z[tail_mask])))
            tail_fraction = tail_count / count
            score = tail_fraction * tail_strength
            near_edge = (
                left == 0 or top == 0 or right == width or bottom == height
            )
            if near_edge:
                score *= 0.25
            median_residual = float(np.median(local_residuals))
            candidates.append(
                (
                    score,
                    left,
                    top,
                    right,
                    bottom,
                    count,
                    median_residual,
                    float(np.median(np.abs(tail_residuals))),
                )
            )

    candidates.sort(reverse=True)
    selected: list[tuple[float, int, int, int, int, int, float, float]] = []
    for candidate in candidates:
        _, left, top, right, bottom, _, _, _ = candidate
        overlaps = False
        for _, other_left, other_top, other_right, other_bottom, *_ in selected:
            intersection = max(0, min(right, other_right) - max(left, other_left)) * max(
                0, min(bottom, other_bottom) - max(top, other_top)
            )
            smaller_area = min(
                (right - left) * (bottom - top),
                (other_right - other_left) * (other_bottom - other_top),
            )
            if smaller_area and intersection / smaller_area > 0.2:
                overlaps = True
                break
        if not overlaps:
            selected.append(candidate)
        if len(selected) >= max_candidates:
            break

    groups: list[list[int]] = []
    group_bounds: list[list[int]] = []
    for index, candidate in enumerate(selected):
        _, left, top, right, bottom, *_ = candidate
        matching = [
            group_index
            for group_index, (other_left, other_top, other_right, other_bottom) in enumerate(group_bounds)
            if max(0, other_left - right, left - other_right) <= 1
            and max(0, other_top - bottom, top - other_bottom) <= 1
        ]
        if not matching:
            groups.append([index])
            group_bounds.append([left, top, right, bottom])
            continue
        first = matching[0]
        groups[first].append(index)
        group_bounds[first] = [
            min(group_bounds[first][0], left),
            min(group_bounds[first][1], top),
            max(group_bounds[first][2], right),
            max(group_bounds[first][3], bottom),
        ]
        for extra in reversed(matching[1:]):
            groups[first].extend(groups.pop(extra))
            other = group_bounds.pop(extra)
            group_bounds[first] = [
                min(group_bounds[first][0], other[0]),
                min(group_bounds[first][1], other[1]),
                max(group_bounds[first][2], other[2]),
                max(group_bounds[first][3], other[3]),
            ]

    x_min, y_min, x_max, y_max = bounds
    x_span, y_span = x_max - x_min, y_max - y_min
    regions: list[dict[str, Any]] = []
    for rank, (group, box) in enumerate(zip(groups, group_bounds), start=1):
        left, top, right, bottom = box
        local_mask = occupied[top:bottom, left:right]
        local_residuals = grid[top:bottom, left:right][local_mask]
        local_standardized = standardized[top:bottom, left:right][local_mask]
        tail = (
            local_standardized < -minimum_tail
            if oriented
            else np.abs(local_standardized) > minimum_tail
        )
        score = max(selected[index][0] for index in group)
        count = int(local_mask.sum())
        median_residual = float(np.median(local_residuals))
        tail_median = float(np.median(np.abs(local_standardized[tail])) * scale)
        surface_bbox = [
            x_min + left / width * x_span,
            y_max - bottom / height * y_span,
            x_min + right / width * x_span,
            y_max - top / height * y_span,
        ]
        regions.append(
            {
                "rank": rank,
                "candidate_type": "depression_candidate" if oriented else "shape_deviation_candidate",
                "relative_score": score,
                "bbox_surface_xy_coordinate_units": surface_bbox,
                "grid_cells": count,
                "median_signed_residual_coordinate_units": median_residual,
                "median_tail_magnitude_coordinate_units": tail_median,
                "near_surface_edge": (
                    left == 0 or top == 0 or right == width or bottom == height
                ),
            }
        )
    return regions


def _project_regions_to_texture(
    texture: Image.Image,
    xyz: np.ndarray,
    faces: np.ndarray,
    face_uvs: np.ndarray,
    regions: list[dict[str, Any]],
) -> Image.Image:
    overlay = Image.new("RGBA", texture.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    face_centers = xyz[faces].mean(axis=1)
    x_pixels = np.rint(face_uvs[:, :, 0] * (texture.width - 1)).astype(np.int32)
    y_pixels = np.rint((1.0 - face_uvs[:, :, 1]) * (texture.height - 1)).astype(np.int32)
    for region in regions:
        left, bottom, right, top = region["bbox_surface_xy_coordinate_units"]
        selected = np.flatnonzero(
            (face_centers[:, 0] >= left)
            & (face_centers[:, 0] <= right)
            & (face_centers[:, 1] >= bottom)
            & (face_centers[:, 1] <= top)
        )
        for index in selected:
            points = [
                (int(x_pixels[index, corner]), int(y_pixels[index, corner]))
                for corner in range(3)
            ]
            draw.polygon(points, fill=(255, 112, 0, 120))
    return Image.alpha_composite(texture.convert("RGBA"), overlay).convert("RGB")


def _physical_candidate_map(
    grid: np.ndarray,
    regions: list[dict[str, Any]],
    bounds: tuple[float, float, float, float],
    *,
    normal_orientation_used: bool,
) -> Image.Image:
    map_width = map_height = 768
    left_margin, top_margin = 54, 34
    image = _residual_heatmap(grid).resize(
        (map_width, map_height), Image.Resampling.NEAREST
    )
    canvas = Image.new("RGB", (left_margin + map_width + 16, top_margin + map_height + 48), "white")
    canvas.paste(image, (left_margin, top_margin))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    x_min, y_min, x_max, y_max = bounds
    legend = (
        "Blue: inward residual / depression side"
        if normal_orientation_used
        else "Signed surface residual (orientation unknown)"
    )
    draw.text((left_margin, 8), legend, fill=(0, 0, 0), font=font)
    draw.text((left_margin, top_margin + map_height + 8), f"X: {x_min:.2f} to {x_max:.2f} PLY units", fill=(0, 0, 0), font=font)
    draw.text((2, top_margin), f"Y max\n{y_max:.2f}", fill=(0, 0, 0), font=font)
    draw.text((2, top_margin + map_height - 18), f"Y min\n{y_min:.2f}", fill=(0, 0, 0), font=font)
    for region in regions:
        left, bottom, right, top = region["bbox_surface_xy_coordinate_units"]
        x0 = left_margin + round((left - x_min) / (x_max - x_min) * map_width)
        x1 = left_margin + round((right - x_min) / (x_max - x_min) * map_width)
        y0 = top_margin + round((y_max - top) / (y_max - y_min) * map_height)
        y1 = top_margin + round((y_max - bottom) / (y_max - y_min) * map_height)
        draw.rectangle((x0, y0, x1, y1), outline=(255, 0, 0), width=3)
        draw.text((x0 + 3, y0 + 3), str(region["rank"]), fill=(0, 0, 0), font=font)
    return canvas


def analyze_ply_surface(
    ply_path: Path,
    output_dir: Path,
    *,
    texture_path: Path | None = None,
    max_candidates: int = 8,
) -> dict[str, Any]:
    """Fit a broad reference surface and project shape deviations into texture UVs."""
    if not ply_path.is_file():
        raise FileNotFoundError(f"PLY file does not exist: {ply_path}")
    if max_candidates < 1:
        raise ValueError("maximum candidates must be positive")

    xyz, faces, face_uvs, texture_file, normal_z = _parse_ply(ply_path)
    if len(xyz) < 20:
        raise ValueError("PLY has too few vertices for reference-surface analysis")
    residuals, inliers, robust_scale = _fit_reference_surface(xyz)
    if texture_path is None and texture_file:
        sibling_texture = ply_path.parent / texture_file
        if sibling_texture.is_file():
            texture_path = sibling_texture
    if texture_path is not None and not texture_path.is_file():
        raise FileNotFoundError(f"PLY texture image does not exist: {texture_path}")
    if faces is None or face_uvs is None:
        raise ValueError(
            "PLY has no triangular texture-UV faces; use the textured mesh PLY for "
            "photo-aligned surface analysis"
        )
    if texture_path is None:
        raise ValueError(
            "PLY has no resolvable TextureFile; supply the matching image with --texture"
        )

    with Image.open(texture_path) as source:
        texture = source.convert("RGB")
    residual_map, occupancy = _project_to_texture(
        residuals, faces, face_uvs, texture.size, robust_scale
    )
    surface_grid, surface_occupancy, surface_bounds = _surface_residual_grid(
        xyz, residuals
    )
    regions = _select_surface_regions(
        surface_grid,
        surface_occupancy,
        surface_bounds,
        robust_scale,
        max_candidates,
        normal_z=normal_z,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    residual_path = output_dir / "ply_surface_residual.png"
    _residual_heatmap(residual_map).save(residual_path)
    physical_map_path = output_dir / "ply_surface_physical_candidates.png"
    _physical_candidate_map(
        surface_grid,
        regions,
        surface_bounds,
        normal_orientation_used=normal_z is not None and abs(normal_z) >= 0.25,
    ).save(physical_map_path)

    score_map = np.zeros(residual_map.shape, dtype=np.uint8)
    valid = (occupancy > 0) & np.isfinite(residual_map)
    score_scale = max(float(np.percentile(np.abs(residual_map[valid]), 99.9)), 1e-8)
    score_values = np.clip(np.abs(residual_map[valid]) / score_scale, 0, 1)
    score_map[valid] = np.rint(score_values * 255).astype(np.uint8)
    score_path = output_dir / "ply_surface_score.png"
    Image.fromarray(score_map).save(score_path)

    overlay = _project_regions_to_texture(texture, xyz, faces, face_uvs, regions)
    overlay_path = output_dir / "ply_surface_candidates.png"
    overlay.save(overlay_path)

    report: dict[str, Any] = {
        "status": "ply_surface_shape_screened",
        "method": "robust_quadratic_residual_physical_xy_grid_and_uv_projection",
        "ply_path": str(ply_path),
        "texture_path": str(texture_path),
        "texture_size_px": list(texture.size),
        "vertex_count": int(len(xyz)),
        "triangle_count": int(len(faces)),
        "coordinate_units": "not declared in PLY",
        "coordinate_bounds": {
            axis: [float(xyz[:, index].min()), float(xyz[:, index].max())]
            for index, axis in enumerate(("x", "y", "z"))
        },
        "fit_inlier_count": int(inliers.sum()),
        "fit_inlier_fraction": float(inliers.mean()),
        "residual_robust_scale_coordinate_units": float(robust_scale),
        "median_normal_z": normal_z,
        "normal_orientation_used": bool(normal_z is not None and abs(normal_z) >= 0.25),
        "residual_score_normalizer_coordinate_units": score_scale,
        "residual_percentiles_coordinate_units": {
            str(percentile): float(value)
            for percentile, value in zip(
                (1, 5, 50, 95, 99),
                np.percentile(residuals, (1, 5, 50, 95, 99)),
            )
        },
        "texture_coverage_fraction": float(np.mean(occupancy > 0)),
        "surface_grid_size": list(surface_grid.shape),
        "surface_grid_bounds_xy_coordinate_units": [
            surface_bounds[0],
            surface_bounds[1],
            surface_bounds[2],
            surface_bounds[3],
        ],
        "regions": regions,
        "residual_map": str(residual_path),
        "score_map": str(score_path),
        "physical_candidate_map": str(physical_map_path),
        "candidate_overlay": str(overlay_path),
        "registration_note": (
            "Mesh UVs project candidates onto the PLY texture image. This is not "
            "registration to the ultrasonic CSV axes and does not establish that "
            "a shape anomaly is a dent."
        ),
        "warning": (
            "Regions are selected in physical X/Y space and projected through mesh "
            "UVs. Where usable vertex normals exist, inward signed deviations are "
            "ranked as depression candidates; otherwise both deviation signs are "
            "screened. They are not confirmed dents. Curvature, scan noise, surface "
            "weave, mesh artifacts, and acquisition pose can produce candidates. "
            "PLY units are undeclared; verify physical units and inspect each region."
        ),
        "report_path": str(output_dir / "ply_surface_report.json"),
    }
    (output_dir / "ply_surface_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
