import React, { useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Download,
  FileImage,
  FileSpreadsheet,
  FileText,
  History,
  LoaderCircle,
  Minus,
  PackageOpen,
  Plus,
  RefreshCw,
  ScanLine,
  ZoomIn,
} from "lucide-react";
import { retryInspectionReport } from "../services/api";

function legacyFileUrl(path) {
  if (!path) return "";
  if (String(path).startsWith("/api/")) return path;
  return `/api/files?path=${encodeURIComponent(path)}`;
}

function makeJetGradient() {
  const stops = [];
  for (let index = 0; index <= 16; index += 1) {
    const value = index / 16;
    const channel = (offset) => Math.round(Math.max(0, Math.min(1, 1.5 - Math.abs(4 * value - offset))) * 255);
    const rgb = [
      channel(3),
      channel(2),
      channel(1),
    ];
    stops.push(`rgb(${rgb.join(",")}) ${(value * 100).toFixed(2)}%`);
  }
  return `linear-gradient(90deg,${stops.join(",")})`;
}

export default function ResultPage({ result, onReset, onOpenHistory }) {
  const parameters = result.parameters || {};
  const cscan = result.metadata || result.cscan_metadata || {};
  const [zoom, setZoom] = useState(1);
  const [scanReady, setScanReady] = useState(false);
  const [reportStatus, setReportStatus] = useState(result.report_status || (result.report ? "generated" : "pending"));
  const [reportError, setReportError] = useState(result.report_error || "");
  const [retrying, setRetrying] = useState(false);
  const viewportRef = useRef(null);
  const dragRef = useRef(null);
  const inspectionId = result.inspection_id;

  const assetUrl = (name) => {
    if (result[`${name}_url`]) return result[`${name}_url`];
    if (inspectionId) return `/api/inspections/${encodeURIComponent(inspectionId)}/assets/${name}`;
    return legacyFileUrl(result[name]);
  };
  const reportUrl = result.report || (inspectionId ? `/api/inspection/${inspectionId}/report` : "");
  const packageUrl = result.package || (inspectionId ? `/api/inspection/${inspectionId}/package` : "");

  async function retryReport() {
    if (!inspectionId) return;
    setRetrying(true);
    setReportError("");
    try {
      await retryInspectionReport(inspectionId);
      setReportStatus("generated");
    } catch (error) {
      setReportStatus("failed");
      setReportError(error.message);
    } finally {
      setRetrying(false);
    }
  }

  function startPan(event) {
    if (zoom <= 1 || !viewportRef.current) return;
    dragRef.current = {
      x: event.clientX,
      y: event.clientY,
      left: viewportRef.current.scrollLeft,
      top: viewportRef.current.scrollTop,
    };
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function pan(event) {
    if (!dragRef.current || !viewportRef.current) return;
    viewportRef.current.scrollLeft = dragRef.current.left - (event.clientX - dragRef.current.x);
    viewportRef.current.scrollTop = dragRef.current.top - (event.clientY - dragRef.current.y);
  }

  const scanGradient = makeJetGradient();

  return (
    <main className="page-content result-page">
      <motion.div
        className="result-heading"
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
      >
        <div>
          <button className="back-link" type="button" onClick={onReset}><ArrowLeft size={16} /> New inspection</button>
          <div className="eyebrow"><span className="eyebrow-line" /> INSPECTION COMPLETE / {result.inspection_id || "LOCAL RESULT"}</div>
          <h1>Prediction <span className="gradient-title">results.</span></h1>
          <p>AI-generated estimate · {result.report_id || "Report processing complete"}</p>
        </div>
        <div className={`report-status large ${reportStatus === "generated" ? "available" : "unavailable"}`}>
          {reportStatus === "generated" ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
          {reportStatus === "generated" ? "REPORT READY" : "REPORT NEEDS ATTENTION"}
        </div>
      </motion.div>

      {result.inference_mode === "exploratory_demo" && (
        <div className="metadata-warning experimental-result-warning" role="alert">
          <AlertTriangle size={17} />
          <span>This output used an exploratory cross-validation checkpoint that did not reliably outperform the mean baseline; treat it as a software demo, not an inspection result.</span>
        </div>
      )}

      <motion.section className="result-grid" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.1 }}>
        <article className="panel result-image-panel">
          <div className="panel-heading compact">
            <div><div className="section-kicker">01 / SOURCE</div><h2>Surface image</h2></div>
            <FileImage size={18} className="panel-heading-icon" />
          </div>
          <div className="source-image-frame">
            <img src={assetUrl("surface")} alt="Uploaded composite surface" />
            <span className="image-overlay-tag">ORIGINAL INPUT</span>
          </div>
          <div className="image-caption">
            <span>{result.surface?.split(/[\\/]/).pop() || result.component_id || "Uploaded component"}</span>
            <span>MODEL INPUT · INFERENCE ONLY</span>
          </div>
        </article>

        <article className="panel result-image-panel scan-panel">
          <div className="panel-heading compact">
            <div><div className="section-kicker">02 / SYNTHETIC OUTPUT</div><h2>Generated C-scan</h2></div>
            <span className="channel-chip">{cscan.channel || "CSV-derived"}</span>
          </div>
          <div className="scan-tools">
            <span><ZoomIn size={14} /> Zoom &amp; pan</span>
            <div className="zoom-controls">
              <button type="button" onClick={() => setZoom((value) => Math.max(1, value - 0.25))} aria-label="Zoom out"><Minus size={15} /></button>
              <span>{Math.round(zoom * 100)}%</span>
              <button type="button" onClick={() => setZoom((value) => Math.min(3, value + 0.25))} aria-label="Zoom in"><Plus size={15} /></button>
              <button type="button" onClick={() => setZoom(1)} aria-label="Reset zoom">Reset</button>
            </div>
          </div>
          <div
            ref={viewportRef}
            className={`scan-viewport${zoom > 1 ? " zoomed" : ""}`}
            onPointerDown={startPan}
            onPointerMove={pan}
            onPointerUp={() => { dragRef.current = null; }}
            onPointerCancel={() => { dragRef.current = null; }}
          >
            <div className="scan-image-wrap">
              <img
                className={`generated-scan${scanReady ? " scan-ready" : ""}`}
                style={{ width: `${zoom * 100}%`, maxHeight: `${zoom * 280}px` }}
                src={assetUrl("cscan")}
                alt="Model-generated C-scan derived from the synthetic CSV"
                onLoad={() => setScanReady(true)}
              />
              <div className="scan-sweep" aria-hidden="true" />
              {!scanReady && <div className="scan-placeholder"><LoaderCircle className="spin" size={20} /> Loading scan image</div>}
            </div>
          </div>
          <div className="scan-legend">
            <div className="legend-labels"><span>{Number.isFinite(cscan.value_min) ? cscan.value_min.toPrecision(4) : "Min"}</span><span>{Number.isFinite(cscan.value_max) ? cscan.value_max.toPrecision(4) : "Max"} {cscan.channel || ""}</span></div>
            <div className="jet-legend" style={{ background: scanGradient }} />
            <div className="axis-labels">
              <span>X · WIDTH {cscan.x_min_mm ?? "—"}–{cscan.x_max_mm ?? "—"} mm</span>
              <span>Y · LENGTH {cscan.y_min_mm ?? "—"}–{cscan.y_max_mm ?? "—"} mm</span>
            </div>
          </div>
          <div className="image-caption">
            <span>GRID {cscan.height ?? "—"} × {cscan.width ?? "—"}</span>
            <span>COLOR FROM CSV SIGNAL · {cscan.colormap || "JET"}</span>
          </div>
        </article>
      </motion.section>

      <motion.section className="report-panel panel" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2 }}>
        <div className="report-copy">
          <span className={`report-emblem ${reportStatus === "generated" ? "complete" : "attention"}`}>
            {reportStatus === "generated" ? <FileText size={22} /> : <RefreshCw size={22} />}
          </span>
          <div>
            <div className="section-kicker">03 / AUTOMATED DOCUMENTATION</div>
            <h2>{reportStatus === "generated" ? "Inspection report ready" : "Report generation needs attention"}</h2>
            <p>{reportStatus === "generated"
              ? "A PDF summary was generated from this inspection’s saved image, model output, and CSV."
              : reportError || "The prediction is saved. Retry PDF generation without running inference again."}</p>
          </div>
        </div>
        <div className="report-actions">
          {reportStatus === "generated" ? (
            <a className="button-primary" href={reportUrl}><Download size={17} /> Download PDF report</a>
          ) : (
            <button className="button-primary" type="button" disabled={retrying || !inspectionId} onClick={retryReport}>
              {retrying ? <LoaderCircle className="spin" size={17} /> : <RefreshCw size={16} />}
              Retry report
            </button>
          )}
          {packageUrl && reportStatus === "generated" && (
            <a className="button-secondary" href={packageUrl}><PackageOpen size={17} /> Complete ZIP</a>
          )}
        </div>
      </motion.section>

      <section className="result-lower-grid">
        <article className="panel detail-panel">
          <div className="panel-heading compact">
            <div><div className="section-kicker">04 / RECORD</div><h2>Inspection details</h2></div>
          </div>
          <dl className="detail-grid">
            <div><dt>Inspection ID</dt><dd>{result.inspection_id || "Not available"}</dd></div>
            <div><dt>Component ID</dt><dd>{result.component_id || "Not provided"}</dd></div>
            <div><dt>Material</dt><dd>{parameters.material || "Not provided"}</dd></div>
            <div><dt>Thickness</dt><dd>{parameters.thickness_mm ? `${parameters.thickness_mm} mm` : "Not provided"}</dd></div>
            <div><dt>Layup</dt><dd>{parameters.layup || "Not provided"}</dd></div>
            <div><dt>Plies</dt><dd>{parameters.plies || "Not provided"}</dd></div>
            <div><dt>Inspection depth</dt><dd>{result.inspection_depth_mm ? `${result.inspection_depth_mm} mm` : "Not provided"}</dd></div>
            <div><dt>Model parameter mode</dt><dd>{result.model_parameter_mode || "Unknown"}</dd></div>
            <div><dt>Checkpoint mode</dt><dd>{result.inference_mode || "Unknown"}</dd></div>
          </dl>
          {result.parameter_limitation && <p className="metadata-warning result-warning"><AlertTriangle size={15} />{result.parameter_limitation}</p>}
        </article>

        <article className="panel output-panel">
          <div className="panel-heading compact">
            <div><div className="section-kicker">05 / EXPORT</div><h2>Download outputs</h2></div>
          </div>
          <div className="output-links">
            <a href={assetUrl("csv")} download><FileSpreadsheet size={17} /><span><b>Generated CSV</b><small>Coordinate matrix · dB + mV</small></span><Download size={15} /></a>
            <a href={assetUrl("cscan")} download><ScanLine size={17} /><span><b>C-scan image</b><small>CSV-derived visualization</small></span><Download size={15} /></a>
            <a href={assetUrl("surface")} download><FileImage size={17} /><span><b>Original surface image</b><small>Saved inspection input</small></span><Download size={15} /></a>
          </div>
          <div className="result-disclaimer"><AlertTriangle size={15} /> Prediction is a model estimate, not a real inspection.</div>
        </article>
      </section>

      <div className="result-footer-actions">
        <button className="button-secondary" type="button" onClick={onReset}><ArrowLeft size={16} /> Start another inspection</button>
        {result.inspection_id && <button className="button-tertiary" type="button" onClick={onOpenHistory}><History size={15} /> Inspection history</button>}
      </div>
    </main>
  );
}
