"""Dependency-free local web UI for the conditioned C-scan prototype."""

from __future__ import annotations

import html
import json
import mimetypes
import uuid
import csv
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from .pipeline import generate
from .validation import GenerationRequest


def _write_transformer_csv(path: Path, values: object) -> None:
    array = values.tolist()
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow([""] + [f"{x} mm" for x in range(len(array[0]))])
        for y, row in enumerate(array):
            writer.writerow([f"{y} mm"] + [f"{float(value):.9g}" for value in row])


def generate_transformer_web(
    request: GenerationRequest, output_dir: Path, checkpoint_path: Path
) -> dict[str, object]:
    try:
        import torch
        from models.inspection_transformer import (
            InspectionTransformer,
            damage_mask,
            image_condition,
        )
        from .cscan import load_measurement_csv, write_heatmap
    except ImportError as error:
        raise RuntimeError("PyTorch and the project transformer dependencies are required") from error
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"transformer checkpoint does not exist: {checkpoint_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("format_version") != 2:
        raise ValueError("transformer checkpoint is obsolete; retrain the variable-grid model")
    shapes = checkpoint.get("shapes", [])
    if not shapes:
        raise ValueError("transformer checkpoint does not declare output grid shapes")
    height, width = max(shapes, key=lambda shape: shape[0] * shape[1])
    model = InspectionTransformer(**checkpoint["architecture"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    location = {
        "center": (0.5, 0.5), "top_left": (0.2, 0.2),
        "top_right": (0.8, 0.2), "bottom_left": (0.2, 0.8),
        "bottom_right": (0.8, 0.8),
    }[request.damage_location]
    image = image_condition(request.surface_image)
    condition = torch.tensor([[
        request.thickness_mm / 10.0,
        request.damage_width_mm / width,
        request.damage_height_mm / height,
        location[0], location[1],
        float(image[0]), float(image[1]), float(image[2]),
    ]], dtype=torch.float32, device=device)
    input_grid = torch.zeros((1, 2, height, width), device=device)
    with torch.no_grad():
        prediction = model(input_grid, condition)[0].cpu()
    prediction = prediction * checkpoint["std"].reshape(2, 1, 1) + checkpoint["mean"].reshape(2, 1, 1)
    mask = damage_mask(
        request.damage_width_mm, request.damage_height_mm, request.damage_location,
        torch.device("cpu"), height, width,
    )
    prediction = prediction + mask.unsqueeze(0) * prediction.abs().mean(dim=(1, 2), keepdim=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    channels = (("dB", prediction[0]), ("mV", prediction[1]))
    outputs: dict[str, object] = {}
    for channel, values in channels:
        csv_path = output_dir / f"predicted_{channel}.csv"
        image_path = output_dir / f"predicted_{channel}.png"
        _write_transformer_csv(csv_path, values)
        write_info = write_heatmap(load_measurement_csv(csv_path), image_path)
        outputs[channel] = {"csv": csv_path.as_posix(), "image": image_path.as_posix(), **write_info}
    result = {
        "status": "complete",
        "model": "InspectionTransformerVariableGrid",
        "device": str(device),
        "experimental": True,
        "input": {
            "surface_image": request.surface_image.as_posix(),
            "material": request.material,
            "thickness_mm": request.thickness_mm,
            "damage_width_mm": request.damage_width_mm,
            "damage_height_mm": request.damage_height_mm,
            "damage_location": request.damage_location,
        },
        "predicted_channels": outputs,
        "yolo": {"status": "not_available", "detections": [], "note": "No trained YOLO weights; no boxes fabricated."},
        "note": "Experimental transformer reconstruction. It is not validated hidden-damage prediction.",
    }
    (output_dir / "inspection_report.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


PAGE_STYLE = """
<style>
:root{--ink:#172033;--muted:#657084;--line:#dfe5ee;--brand:#2457d6;--brand-dark:#163a98;
--surface:#f5f7fb;--card:#fff;--warning:#fff7df;--warning-line:#e6be54}
*{box-sizing:border-box}body{margin:0;background:var(--surface);color:var(--ink);
font:15px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
.shell{max-width:1120px;margin:0 auto;padding:34px 22px 56px}.topbar{display:flex;justify-content:
space-between;align-items:center;gap:18px;margin-bottom:42px}.brand{display:flex;align-items:center;
gap:12px;font-weight:800;letter-spacing:-.02em;font-size:20px}.brand-mark{display:grid;place-items:
center;width:38px;height:38px;border-radius:11px;background:var(--brand);color:#fff;font-weight:900}
.eyebrow{text-transform:uppercase;letter-spacing:.14em;font-size:11px;font-weight:800;color:var(--brand)}
h1{font-size:clamp(30px,5vw,52px);line-height:1.06;letter-spacing:-.045em;margin:0 0 14px}
h2{font-size:20px;margin:0 0 6px;letter-spacing:-.02em}.lede{color:var(--muted);max-width:650px;
font-size:17px;margin:0}.hero{margin-bottom:28px}.status{display:inline-flex;align-items:center;
gap:8px;border:1px solid var(--warning-line);background:var(--warning);border-radius:999px;
padding:7px 12px;font-size:12px;font-weight:700;color:#75550c}.dot{width:8px;height:8px;
border-radius:50%;background:#d89c14}.layout{display:grid;grid-template-columns:minmax(0,1fr) 340px;
gap:22px}.card{background:var(--card);border:1px solid var(--line);border-radius:18px;
box-shadow:0 8px 25px rgba(35,55,90,.05);padding:26px}.section-head{display:flex;justify-content:
space-between;align-items:start;gap:16px;margin-bottom:22px}.section-copy{color:var(--muted);
font-size:13px;margin:0}.fields{display:grid;grid-template-columns:1fr 1fr;gap:18px}.field{display:
flex;flex-direction:column;gap:7px}.field.full{grid-column:1/-1}label{font-size:13px;font-weight:750}
.hint{font-size:12px;color:var(--muted);font-weight:400}.input,select{font:inherit;width:100%;
border:1px solid #cfd7e4;border-radius:10px;padding:11px 12px;background:#fff;color:var(--ink)}
.input:focus,select:focus{outline:3px solid #dce6ff;border-color:var(--brand)}input[type=file]{padding:9px}
.location-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}.location-grid label{font-weight:500}
.location-grid input{position:absolute;opacity:0}.location-grid span{display:block;text-align:center;
border:1px solid var(--line);border-radius:9px;padding:9px 4px;color:var(--muted);cursor:pointer}
.location-grid input:checked+span{border-color:var(--brand);background:#eef3ff;color:var(--brand);
font-weight:750}.actions{display:flex;align-items:center;gap:14px;margin-top:24px}.button{border:0;
border-radius:10px;background:var(--brand);color:#fff;font:inherit;font-weight:750;padding:12px 20px;
cursor:pointer}.button:hover{background:var(--brand-dark)}.small{color:var(--muted);font-size:12px}
.side{display:flex;flex-direction:column;gap:22px}.side ul{list-style:none;padding:0;margin:16px 0 0}
.side li{display:flex;gap:10px;align-items:start;padding:11px 0;border-top:1px solid var(--line);
color:var(--muted);font-size:13px}.check{color:#2d8a5d;font-weight:900}.footer{margin-top:28px;
color:var(--muted);font-size:12px;text-align:center}@media(max-width:800px){.layout{grid-template-columns:
1fr}.side{display:grid;grid-template-columns:1fr 1fr}.topbar{margin-bottom:28px}}@media(max-width:540px){
.shell{padding:24px 14px 40px}.fields,.side{grid-template-columns:1fr}.fields .full{grid-column:auto}
.card{padding:20px}.actions{align-items:stretch;flex-direction:column}.button{width:100%}}
.result-card{max-width:1120px;margin:0 auto;padding:28px 22px 56px}.result-hero{display:flex;
justify-content:space-between;align-items:start;gap:18px;margin-bottom:24px}.complete{color:#23784e;
font-weight:800;font-size:13px}.scan{width:100%;display:block;image-rendering:auto;border-radius:12px;
border:1px solid var(--line);background:#0e2149}.scan-wrap{background:#edf1f8;border-radius:14px;
padding:12px;margin:20px 0}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}
.metric{border:1px solid var(--line);border-radius:12px;padding:14px}.metric strong{display:block;font-size:20px}
.metric span{color:var(--muted);font-size:12px}.downloads{display:flex;flex-wrap:wrap;gap:10px}.link-button{
display:inline-block;text-decoration:none;color:var(--brand);border:1px solid #c9d6f7;border-radius:9px;
padding:9px 13px;font-weight:700;font-size:13px}.back{color:var(--muted);text-decoration:none;font-size:13px}
@media(max-width:650px){.metrics{grid-template-columns:1fr 1fr}.result-hero{display:block}}
</style>
"""

FORM = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inspectra | C-scan generator</title>{PAGE_STYLE}</head><body>
<main class="shell"><header class="topbar"><div class="brand"><span class="brand-mark">IS</span>
Inspectra</div><span class="small">Composite inspection workspace</span></header>
<section class="hero"><p class="eyebrow">Inspection synthesis</p><h1>Turn plate details into a clear C-scan.</h1>
<p class="lede">Upload a surface reference, describe the inspection conditions, and test the
variable-grid transformer with separate predicted mV and dB C-scans.</p></section>
<div class="layout"><section class="card"><div class="section-head"><div><h2>Inspection inputs</h2>
<p class="section-copy">Provide the known information for this plate.</p></div>
<span class="status"><span class="dot"></span>Development model</span></div>
<form method="post" action="/generate" enctype="multipart/form-data">
<div class="fields"><div class="field full"><label for="surface_image">Surface image <span class="hint">PNG or JPG</span></label>
<input class="input" id="surface_image" type="file" name="surface_image" accept=".png,.jpg,.jpeg" required></div>
<div class="field"><label for="material">Material</label><input class="input" id="material" name="material" value="CFRP" required></div>
<div class="field"><label for="thickness_mm">Thickness <span class="hint">mm</span></label>
<input class="input" id="thickness_mm" name="thickness_mm" type="number" min="0.001" step="0.001" placeholder="e.g. 3.0" required></div>
<div class="field"><label for="damage_width_mm">Damage width <span class="hint">mm</span></label>
<input class="input" id="damage_width_mm" name="damage_width_mm" type="number" min="0.001" step="0.001" placeholder="e.g. 20" required></div>
<div class="field"><label for="damage_height_mm">Damage height <span class="hint">mm</span></label>
<input class="input" id="damage_height_mm" name="damage_height_mm" type="number" min="0.001" step="0.001" placeholder="e.g. 15" required></div>
<div class="field full"><label>Damage location</label><div class="location-grid">
<label><input type="radio" name="damage_location" value="top_left"><span>Top left</span></label>
<label><input type="radio" name="damage_location" value="top_right"><span>Top right</span></label>
<label><input type="radio" name="damage_location" value="center" checked><span>Center</span></label>
<label><input type="radio" name="damage_location" value="bottom_left"><span>Bottom left</span></label>
<label><input type="radio" name="damage_location" value="bottom_right"><span>Bottom right</span></label>
</div></div></div><div class="actions"><button class="button" type="submit">Generate C-scan</button>
<span class="small">The result is saved locally in the outputs folder.</span></div></form></section>
<aside class="side"><section class="card"><h2>What you receive</h2><ul>
<li><span class="check">✓</span><span>Separate transformer mV and dB prediction grids.</span></li>
<li><span class="check">✓</span><span>Native-shape heatmaps with coordinates and colorbars.</span></li>
<li><span class="check">✓</span><span>Transparent model and YOLO availability status.</span></li></ul></section>
<section class="card"><h2>Model note</h2><p class="section-copy">Transformer output is experimental reconstruction.
YOLO boxes are shown only when a real trained detector is supplied; this interface never invents detections.</p></section></aside></div>
<p class="footer">Local-only workspace · No files are uploaded to an external service</p></main></body></html>"""


def result_page(result: dict[str, object]) -> str:
    channels = result.get("predicted_channels", {})
    if not isinstance(channels, dict) or not channels:
        raise ValueError("generation result has no transformer channels")
    report_value = Path(str(next(iter(channels.values()))["image"])).parent / "inspection_report.json"
    report_href = "/files/" + quote(report_value.as_posix(), safe="/")
    inputs = result.get("input", {})
    if not isinstance(inputs, dict):
        inputs = {}
    location = str(inputs.get("damage_location", "center")).replace("_", " ").title()
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Inspectra | Result</title>
{PAGE_STYLE}</head><body><main class="result-card"><header class="topbar"><div class="brand">
<span class="brand-mark">IS</span>Inspectra</div><a class="back" href="/">← New inspection</a></header>
<section class="result-hero"><div><p class="eyebrow">Inspection result</p><h1>Generated C-scan</h1>
<p class="lede">Your inspection grid and visual preview are ready for review.</p></div>
<span class="complete">● Generation complete</span></section>
<section class="card"><div class="section-head"><div><h2>Transformer prediction</h2>
<p class="section-copy">Separate experimental predictions from the variable-grid transformer.</p></div>
<span class="status"><span class="dot"></span>Experimental output</span></div>
{''.join(f'<h3>{html.escape(channel)} channel</h3><div class="scan-wrap"><img class="scan" src="/files/{quote(Path(str(info["image"])).as_posix(), safe="/")}" alt="Predicted {html.escape(channel)} C-scan"></div><div class="downloads"><a class="link-button" href="/files/{quote(Path(str(info["image"])).as_posix(), safe="/")}" target="_blank">Open {html.escape(channel)} PNG</a><a class="link-button" href="/files/{quote(Path(str(info["csv"])).as_posix(), safe="/")}" download>Download {html.escape(channel)} CSV</a></div>' for channel, info in channels.items() if isinstance(info, dict))}
<div class="metrics"><div class="metric"><strong>{html.escape(str(next(iter(channels.values())).get("width", "—")))} × {html.escape(str(next(iter(channels.values())).get("height", "—")))}</strong><span>Grid dimensions</span></div>
<div class="metric"><strong>{html.escape(str(inputs.get("thickness_mm", "—")))} mm</strong><span>Thickness</span></div>
<div class="metric"><strong>{html.escape(str(inputs.get("damage_width_mm", "—")))} × {html.escape(str(inputs.get("damage_height_mm", "—")))}</strong><span>Damage area (mm)</span></div>
<div class="metric"><strong>{html.escape(location)}</strong><span>Damage location</span></div></div>
<h2>Download outputs</h2><p class="section-copy" style="margin:6px 0 14px">Keep these files with the inspection record.</p>
<div class="downloads"><a class="link-button" href="{report_href}" download>Download JSON report</a></div>
<p class="section-copy" style="margin-top:18px">YOLO status: no trained detector supplied; no bounding boxes were fabricated.</p></section>
<p class="footer">Model: {html.escape(str(result.get("model", "—")))} · Material: {html.escape(str(inputs.get("material", "—")))} ·
<a class="back" href="/">Run another inspection</a></p></main></body></html>"""


class Handler(BaseHTTPRequestHandler):
    output_root = Path("outputs") / "web"

    def do_GET(self) -> None:
        request_path = urlsplit(self.path).path
        if request_path == "/":
            self._send(200, FORM.encode(), "text/html; charset=utf-8")
            return
        if request_path.startswith("/files/"):
            relative = unquote(request_path.removeprefix("/files/"))
            path = (Path(relative)).resolve()
            root = Path.cwd().resolve()
            try:
                path.relative_to(root)
            except ValueError:
                self.send_error(403)
                return
            if path.is_file():
                content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                self._send(
                    200,
                    path.read_bytes(),
                    content_type,
                )
                return
        self.send_error(404)

    def do_POST(self) -> None:
        if self.path != "/generate":
            self.send_error(404)
            return
        try:
            fields, image_name, image_bytes = self._parse_form()
            if image_name is None or image_bytes is None:
                raise ValueError("surface image is required")
            run_dir = self.output_root / uuid.uuid4().hex
            run_dir.mkdir(parents=True, exist_ok=True)
            suffix = Path(image_name).suffix.lower()
            image_path = run_dir / f"surface_image{suffix}"
            image_path.write_bytes(image_bytes)
            request = GenerationRequest(
                surface_image=image_path,
                material=fields["material"],
                thickness_mm=float(fields["thickness_mm"]),
                damage_width_mm=float(fields["damage_width_mm"]),
                damage_height_mm=float(fields["damage_height_mm"]),
                damage_location=fields["damage_location"],
            )
            result = generate_transformer_web(
                request,
                run_dir,
                Path("models") / "inspection_transformer_deep.pt",
            )
            self._send(200, result_page(result).encode(), "text/html; charset=utf-8")
        except (KeyError, ValueError, FileNotFoundError, RuntimeError) as error:
            self.send_error(400, str(error))

    def _parse_form(self) -> tuple[dict[str, str], str | None, bytes | None]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            raise ValueError("multipart form data is required")
        message = BytesParser(policy=policy.default).parsebytes(
            b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body
        )
        fields: dict[str, str] = {}
        image_name: str | None = None
        image_bytes: bytes | None = None
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if name == "surface_image":
                image_name = Path(part.get_filename() or "").name
                image_bytes = part.get_payload(decode=True)
            elif name:
                fields[name] = str(part.get_payload(decode=True), "utf-8")
        return fields, image_name, image_bytes

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    Handler.output_root.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"C-SCAN prototype running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()
