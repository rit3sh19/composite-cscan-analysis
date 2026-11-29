"""Generate downloadable inspection PDFs and packages from saved outputs."""

from __future__ import annotations

import csv
import html
import json
import math
import zipfile
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as PDFImage,
    Flowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.cscan.cscan_generator import jet_colormap


NAVY = colors.HexColor("#0A2038")
CYAN = colors.HexColor("#00B9D6")
SLATE = colors.HexColor("#52667B")
PALE = colors.HexColor("#EAF3F7")
ROOT = Path(__file__).resolve().parents[2]


class InspectionReportError(ValueError):
    """Raised when saved inspection data is incomplete or invalid for reporting."""


def _asset_path(metadata: dict[str, Any], key: str) -> Path:
    assets = metadata.get("assets")
    if not isinstance(assets, dict) or not isinstance(assets.get(key), str):
        raise InspectionReportError(f"inspection metadata is missing the {key} asset")
    candidate = (ROOT / assets[key]).resolve()
    try:
        candidate.relative_to(ROOT.resolve())
    except ValueError as error:
        raise InspectionReportError(f"{key} asset resolves outside the project") from error
    if not candidate.is_file():
        raise InspectionReportError(f"saved {key} asset is unavailable")
    return candidate


def _display(value: Any) -> str:
    if value is None or value == "":
        return "Not provided"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=23,
            leading=29,
            textColor=NAVY,
            alignment=TA_CENTER,
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=NAVY,
            spaceBefore=8,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodySmall",
            parent=styles["BodyText"],
            fontSize=8.5,
            leading=12,
            textColor=SLATE,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Cell",
            parent=styles["BodyText"],
            fontSize=8,
            leading=10,
            wordWrap="CJK",
        )
    )
    styles.add(
        ParagraphStyle(
            name="CellHeader",
            parent=styles["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            textColor=colors.white,
        )
    )
    return styles


def _cell(value: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(html.escape(_display(value)), style)


def _table(rows: list[list[Any]], widths: list[float] | None = None) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD7E2")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _label_table(rows: list[tuple[str, Any]], styles) -> Table:
    data = [
        [
            Paragraph(f"<b>{html.escape(label)}</b>", styles["Cell"]),
            _cell(value, styles["Cell"]),
        ]
        for label, value in rows
    ]
    table = Table(data, colWidths=[48 * mm, 116 * mm], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), PALE),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD7E2")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def _summarize_csv(path: Path) -> dict[str, Any]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames or []
        rows = list(reader)
    if not columns or not rows:
        raise InspectionReportError("generated CSV has no header or data rows")
    if not {"x_mm", "y_mm"}.issubset(columns):
        raise InspectionReportError("generated CSV is missing physical coordinate columns")

    values: dict[str, list[float]] = {column: [] for column in columns}
    for row_number, row in enumerate(rows, start=2):
        for column in columns:
            try:
                value = float(row[column])
            except (TypeError, ValueError) as error:
                raise InspectionReportError(
                    f"generated CSV contains a non-numeric value at row {row_number}"
                ) from error
            if not math.isfinite(value):
                raise InspectionReportError(
                    f"generated CSV contains a non-finite value at row {row_number}"
                )
            values[column].append(value)

    ranges = {
        column: [min(column_values), max(column_values)]
        for column, column_values in values.items()
    }
    return {
        "columns": columns,
        "rows": len(rows),
        "ranges": ranges,
        "preview": rows[:5],
    }


def _fit_image(path: Path, max_width: float, max_height: float) -> PDFImage:
    image = PDFImage(str(path))
    scale = min(max_width / image.imageWidth, max_height / image.imageHeight)
    image.drawWidth = image.imageWidth * scale
    image.drawHeight = image.imageHeight * scale
    return image


def _high_resolution_scan(path: Path) -> tuple[BytesIO, int, int]:
    with PILImage.open(path) as source:
        image = source.convert("RGB")
        original_width, original_height = image.size
        image = image.resize(
            (original_width * 8, original_height * 8),
            resample=PILImage.Resampling.NEAREST,
        )
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer, original_width, original_height


def _draw_page(inspection_id: str, report_id: str):
    def draw(canvas, document) -> None:
        canvas.saveState()
        page_width, page_height = A4
        canvas.setStrokeColor(CYAN)
        canvas.setLineWidth(1)
        canvas.line(document.leftMargin, page_height - 17 * mm, page_width - document.rightMargin, page_height - 17 * mm)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.setFillColor(NAVY)
        canvas.drawString(document.leftMargin, page_height - 13 * mm, "COMPOSITE INSPECTION / RESEARCH PROTOTYPE")
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(SLATE)
        canvas.drawRightString(
            page_width - document.rightMargin,
            page_height - 13 * mm,
            f"Inspection {inspection_id}",
        )
        canvas.line(document.leftMargin, 14 * mm, page_width - document.rightMargin, 14 * mm)
        canvas.drawString(document.leftMargin, 9 * mm, f"Report {report_id} | AI estimate, not a certified inspection")
        canvas.drawRightString(page_width - document.rightMargin, 9 * mm, f"Page {document.page}")
        canvas.restoreState()

    return draw


def generate_inspection_report(
    inspection_dir: Path,
    metadata: dict[str, Any],
) -> Path:
    """Build a PDF only from persisted inspection inputs and generated outputs."""
    inspection_dir = Path(inspection_dir).resolve()
    try:
        inspection_dir.relative_to((ROOT / "outputs" / "inspections").resolve())
    except ValueError as error:
        raise InspectionReportError("inspection report directory is outside inspection storage") from error

    surface_path = _asset_path(metadata, "surface")
    csv_path = _asset_path(metadata, "csv")
    cscan_path = _asset_path(metadata, "cscan")
    if not inspection_dir.is_dir():
        raise InspectionReportError("inspection directory is unavailable")

    report_id = str(metadata.get("report_id") or "")
    inspection_id = str(metadata.get("inspection_id") or "")
    if not report_id or not inspection_id:
        raise InspectionReportError("inspection/report identifiers are missing")

    csv_summary = _summarize_csv(csv_path)
    cscan = metadata.get("cscan")
    if not isinstance(cscan, dict):
        raise InspectionReportError("C-scan metadata is unavailable")
    if not {"width", "height", "x_min_mm", "x_max_mm", "y_min_mm", "y_max_mm", "value_min", "value_max", "channel"}.issubset(cscan):
        raise InspectionReportError("C-scan metadata is incomplete")

    with PILImage.open(surface_path) as surface:
        surface_size = surface.size
    with PILImage.open(cscan_path) as scan:
        scan_size = scan.size

    report_time = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metadata["report_generated_at"] = report_time
    styles = _styles()
    body = styles["BodyText"]
    small = styles["BodySmall"]
    heading = styles["SectionHeading"]
    cell = styles["Cell"]
    header_cell = styles["CellHeader"]
    story: list[Any] = [
        Spacer(1, 26 * mm),
        Paragraph("AI-Based Composite Damage Prediction<br/>and C-Scan Generation System", styles["CoverTitle"]),
        Spacer(1, 7 * mm),
        Paragraph(
            "AUTOMATED RESEARCH INSPECTION REPORT",
            ParagraphStyle(
                "CoverKicker",
                parent=body,
                fontName="Helvetica-Bold",
                fontSize=10,
                leading=14,
                textColor=CYAN,
                alignment=TA_CENTER,
                spaceAfter=18,
            ),
        ),
        _label_table(
            [
                ("Inspection ID", inspection_id),
                ("Report ID", report_id),
                ("Component ID", metadata.get("component_id")),
                ("Inspection date/time (UTC)", metadata.get("created_at")),
                ("Processing status", "Prediction and C-scan generated"),
            ],
            styles,
        ),
        Spacer(1, 10 * mm),
        Paragraph(
            "Research prototype. Outputs are model estimates and are not certified "
            "non-destructive testing findings.",
            ParagraphStyle(
                "CoverNotice",
                parent=body,
                fontName="Helvetica-Bold",
                textColor=NAVY,
                alignment=TA_CENTER,
                leading=15,
            ),
        ),
        PageBreak(),
        Paragraph("1. Executive Summary", heading),
        Paragraph(
            "This report records a model-generated two-channel inspection CSV and "
            "a C-scan rendered from that CSV. The model estimates an inspection "
            "signal from the uploaded surface image; this workflow does not confirm "
            "internal damage or replace physical inspection.",
            body,
        ),
        Spacer(1, 3 * mm),
        _label_table(
            [
                ("Inspection status", "Prediction and C-scan generation completed"),
                ("Model parameter mode", metadata.get("model_parameter_mode")),
                ("Predicted defect regions", "Not available"),
                ("Model confidence", "Not available"),
            ],
            styles,
        ),
        Paragraph("2. Component Information", heading),
    ]

    parameters = metadata.get("parameters", {})
    if not isinstance(parameters, dict):
        parameters = {}
    component_rows = [
        ("Component ID", metadata.get("component_id")),
        ("Composite material", parameters.get("material")),
        ("Thickness (mm)", parameters.get("thickness_mm")),
        ("Number of plies", parameters.get("plies")),
        ("Layup configuration", parameters.get("layup")),
        ("Inspection depth (mm)", metadata.get("inspection_depth_mm")),
    ]
    other_parameters = metadata.get("other_parameters", {})
    if isinstance(other_parameters, dict):
        component_rows.extend(
            (str(name), value) for name, value in other_parameters.items()
        )
    story.extend(
        [
            _label_table(component_rows, styles),
            Paragraph(
                html.escape(
                    str(
                        metadata.get(
                            "parameter_limitation",
                            "Parameters are shown as supplied; consult the model mode before interpreting them.",
                        )
                    )
                ),
                small,
            ),
            Paragraph("3. Original Surface Image", heading),
            _fit_image(surface_path, 160 * mm, 92 * mm),
            Paragraph(
                f"File: {html.escape(surface_path.name)} | Dimensions: "
                f"{surface_size[0]} × {surface_size[1]} pixels",
                small,
            ),
            Paragraph(
                f"Preprocessing: validated image, resized to 224 × 224 pixels, "
                "and normalized with ImageNet statistics.",
                small,
            ),
            Paragraph("4. AI Model and Processing Information", heading),
        ]
    )

    model_info = metadata.get("model", {})
    if not isinstance(model_info, dict):
        model_info = {}
    architecture = model_info.get(
        "architecture",
        "ResNet18 feature tokenizer > Transformer Encoder > CNN Generator",
    )
    model_rows = [
        ("Architecture", architecture),
        ("Transformer layers", model_info.get("layers")),
        ("Model dimension", model_info.get("d_model")),
        ("Attention heads", model_info.get("heads")),
        ("Checkpoint", model_info.get("checkpoint")),
        ("Checkpoint mode", model_info.get("checkpoint_mode")),
        ("Checkpoint fold / epoch", f"{_display(model_info.get('fold'))} / {_display(model_info.get('epoch'))}"),
        ("Processed at (UTC)", metadata.get("completed_at")),
    ]
    story.extend(
        [
            _label_table(model_rows, styles),
            Paragraph(
                "The surface image is tokenized by ResNet18, encoded with positional "
                "information by the Transformer, pooled into a latent representation, "
                "and decoded by the CNN Generator. The normalized model output is "
                "inverse-normalized into dB/mV CSV values; the separate C-scan module "
                "reads that CSV to build the scan.",
                small,
            ),
            Paragraph("5. Generated C-Scan Analysis", heading),
        ]
    )
    scan_buffer, scan_width, scan_height = _high_resolution_scan(cscan_path)
    story.append(_fit_buffer_image(scan_buffer, 150 * mm, 125 * mm))
    story.append(
        Paragraph(
            f"Rendered from CSV channel {html.escape(str(cscan['channel']))}. "
            f"Grid: {cscan['width']} columns × {cscan['height']} rows "
            f"({scan_width} × {scan_height} source pixels). X = width "
            f"{cscan['x_min_mm']:g}–{cscan['x_max_mm']:g} mm; Y = length "
            f"{cscan['y_min_mm']:g}–{cscan['y_max_mm']:g} mm. Signal range: "
            f"{cscan['value_min']:g} to {cscan['value_max']:g} "
            f"{html.escape(str(cscan['channel']))}. The PDF image is nearest-neighbor "
            "enlarged for legibility; stored scan pixels and CSV values are unchanged.",
            small,
        )
    )
    story.extend(
        [
            Spacer(1, 2 * mm),
            _JetLegend(
                float(cscan["value_min"]),
                float(cscan["value_max"]),
                str(cscan["channel"]),
            ),
            Paragraph(
                "No defect localization is produced. Color represents the selected "
                "CSV signal only and must not be interpreted as a confirmed physical defect.",
                small,
            ),
            Paragraph("6. Prediction Results", heading),
            _label_table(
                [
                    ("Predicted damage region", "Not available"),
                    ("Estimated depth", "Not available"),
                    ("Damage category", "Not available"),
                    ("Model confidence", "Not available"),
                    ("Interpretation", "Model-generated signal estimate; not a confirmed defect"),
                ],
                styles,
            ),
            Paragraph("7. CSV Data Summary", heading),
        ]
    )

    preview_rows = [
        [_cell(column, header_cell) for column in csv_summary["columns"]]
    ]
    for row in csv_summary["preview"]:
        preview_rows.append([_cell(row[column], cell) for column in csv_summary["columns"]])
    preview_width = 164 * mm / max(len(csv_summary["columns"]), 1)
    story.extend(
        [
            _label_table(
                [
                    ("File", csv_path.name),
                    ("Rows / columns", f"{csv_summary['rows']} / {len(csv_summary['columns'])}"),
                    ("Column names", ", ".join(csv_summary["columns"])),
                    (
                        "X coordinate range (mm)",
                        f"{csv_summary['ranges']['x_mm'][0]:g}–{csv_summary['ranges']['x_mm'][1]:g}",
                    ),
                    (
                        "Y coordinate range (mm)",
                        f"{csv_summary['ranges']['y_mm'][0]:g}–{csv_summary['ranges']['y_mm'][1]:g}",
                    ),
                    (
                        "dB signal range",
                        f"{csv_summary['ranges']['dB'][0]:g}–{csv_summary['ranges']['dB'][1]:g}",
                    ),
                    (
                        "mV signal range",
                        f"{csv_summary['ranges']['mV'][0]:g}–{csv_summary['ranges']['mV'][1]:g}",
                    ),
                ],
                styles,
            ),
            Spacer(1, 3 * mm),
            Paragraph("Representative first five CSV rows", small),
            _table(preview_rows, [preview_width] * len(csv_summary["columns"])),
            Paragraph("8. Conclusion", heading),
            Paragraph(
                "A synthetic inspection matrix and a C-scan were generated from the "
                "uploaded image using the selected model checkpoint. This is a research "
                "estimate only; no confirmed damage location, depth, or category is available.",
                body,
            ),
            Paragraph("9. Technical Notes and Disclaimer", heading),
            Paragraph(
                (
                    "The selected exploratory cross-validation checkpoint did not "
                    "reliably outperform the mean baseline. "
                    if model_info.get("checkpoint_mode") == "exploratory_demo"
                    else ""
                )
                + "This report contains AI-generated composite inspection predictions "
                "based on the provided surface image and recorded component parameters. "
                "Where the checkpoint was trained with unknown metadata, recorded "
                "parameters were not consumed by the model. The dataset is small and "
                "cross-validation results are preliminary; confidence and defect "
                "localization are unavailable. This report is not a substitute for "
                "certified non-destructive testing or engineering inspection. Validate "
                "findings using appropriate inspection procedures before making decisions.",
                body,
            ),
            Spacer(1, 2 * mm),
            Paragraph(
                f"Report generated at {report_time}. Report ID: {html.escape(report_id)}.",
                small,
            ),
        ]
    )

    output_path = inspection_dir / "inspection_report.pdf"
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=23 * mm,
        leftMargin=23 * mm,
        topMargin=23 * mm,
        bottomMargin=21 * mm,
        title="AI-Based Composite Damage Prediction and C-Scan Generation System",
        author="Composite Damage Analysis Prototype",
        subject=f"Inspection {inspection_id}",
    )
    doc.build(story, onFirstPage=_draw_page(inspection_id, report_id), onLaterPages=_draw_page(inspection_id, report_id))
    return output_path


def _fit_buffer_image(buffer: BytesIO, max_width: float, max_height: float) -> PDFImage:
    image_bytes = buffer.getvalue()
    with PILImage.open(BytesIO(image_bytes)) as image:
        width, height = image.size
    image = PDFImage(BytesIO(image_bytes))
    scale = min(max_width / width, max_height / height)
    image.drawWidth = width * scale
    image.drawHeight = height * scale
    return image


class _JetLegend(Flowable):
    """Compact vector legend using the same JET mapping as the C-scan renderer."""

    def __init__(self, value_min: float, value_max: float, channel: str) -> None:
        super().__init__()
        self.width = 164 * mm
        self.height = 15 * mm
        self.value_min = value_min
        self.value_max = value_max
        self.channel = channel

    def draw(self) -> None:
        palette = jet_colormap(np.linspace(0.0, 1.0, 128, dtype=np.float32))
        bar_y = 5 * mm
        bar_h = 4 * mm
        step = self.width / len(palette)
        for index, rgb in enumerate(palette):
            self.canv.setFillColorRGB(float(rgb[0]), float(rgb[1]), float(rgb[2]))
            self.canv.rect(index * step, bar_y, step + 0.2, bar_h, stroke=0, fill=1)
        self.canv.setFillColor(SLATE)
        self.canv.setFont("Helvetica", 7.5)
        self.canv.drawString(0, 1 * mm, f"{self.value_min:g}")
        self.canv.drawRightString(
            self.width,
            1 * mm,
            f"{self.value_max:g} {self.channel}",
        )


def create_inspection_package(inspection_dir: Path, metadata: dict[str, Any]) -> Path:
    """Create a ZIP containing the report, outputs, source image, and metadata."""
    inspection_dir = Path(inspection_dir).resolve()
    try:
        inspection_dir.relative_to((ROOT / "outputs" / "inspections").resolve())
    except ValueError as error:
        raise InspectionReportError("inspection package directory is outside inspection storage") from error

    report_path = inspection_dir / "inspection_report.pdf"
    if not report_path.is_file():
        raise InspectionReportError("inspection PDF report is not available")
    assets = {
        "original_surface": _asset_path(metadata, "surface"),
        "generated_csv": _asset_path(metadata, "csv"),
        "generated_cscan": _asset_path(metadata, "cscan"),
    }
    metadata_path = inspection_dir / "metadata.json"
    if not metadata_path.is_file():
        raise InspectionReportError("inspection metadata file is unavailable")

    package_path = inspection_dir / "inspection_package.zip"
    with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as package:
        package.write(report_path, "inspection_report.pdf")
        for archive_name, path in assets.items():
            package.write(path, path.name if archive_name == "original_surface" else f"{archive_name}{path.suffix}")
        package.write(metadata_path, "inspection_metadata.json")
        cscan_metadata_path = assets["generated_cscan"].with_suffix(".json")
        if cscan_metadata_path.is_file():
            package.write(cscan_metadata_path, "cscan_metadata.json")
    return package_path


def read_inspection_metadata(inspection_dir: Path) -> dict[str, Any]:
    metadata_path = Path(inspection_dir) / "metadata.json"
    if not metadata_path.is_file():
        raise InspectionReportError("inspection metadata is unavailable")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise InspectionReportError("inspection metadata is invalid JSON") from error
    if not isinstance(metadata, dict):
        raise InspectionReportError("inspection metadata must be a JSON object")
    return metadata
