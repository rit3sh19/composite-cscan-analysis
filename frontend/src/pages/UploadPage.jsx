import React, { useEffect, useRef, useState } from "react";
import { motion, useScroll, useTransform } from "framer-motion";
import {
  AlertCircle,
  ArrowUpRight,
  Check,
  Cpu,
  FileImage,
  Layers3,
  LoaderCircle,
  ScanLine,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import PipelineStatus from "../components/PipelineStatus";
import { generateInspection, getHealth } from "../services/api";

const reveal = {
  hidden: { opacity: 0, y: 22 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.55, ease: "easeOut" } },
};

export default function UploadPage({ onComplete }) {
  const [surfaceImage, setSurfaceImage] = useState(null);
  const [preview, setPreview] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [form, setForm] = useState({
    componentId: "",
    material: "",
    thicknessMm: "",
    layup: "",
    plies: "",
    inspectionDepthMm: "",
  });
  const [events, setEvents] = useState({});
  const [error, setError] = useState("");
  const [running, setRunning] = useState(false);
  const [inferenceReady, setInferenceReady] = useState(null);
  const [inferenceMode, setInferenceMode] = useState("unavailable");
  const [healthError, setHealthError] = useState("");
  const fileInputRef = useRef(null);
  const { scrollY } = useScroll();
  const visualOffset = useTransform(scrollY, [0, 500], [0, 24]);

  useEffect(() => {
    if (!surfaceImage) {
      setPreview("");
      return undefined;
    }
    const objectUrl = URL.createObjectURL(surfaceImage);
    setPreview(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [surfaceImage]);

  useEffect(() => {
    let active = true;
    getHealth()
      .then((health) => {
        if (active) {
          setInferenceReady(health.inference_ready === true);
          setInferenceMode(health.inference_mode || "unavailable");
        }
      })
      .catch((requestError) => {
        if (active) {
          setInferenceReady(false);
          setInferenceMode("unavailable");
          setHealthError(requestError.message);
        }
      });
    return () => {
      active = false;
    };
  }, []);

  function update(event) {
    const { name, value } = event.target;
    setForm((current) => ({ ...current, [name]: value }));
  }

  function chooseFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError("Choose a supported image file.");
      return;
    }
    setError("");
    setSurfaceImage(file);
  }

  function onDrop(event) {
    event.preventDefault();
    setIsDragging(false);
    chooseFile(event.dataTransfer.files?.[0]);
  }

  async function submit(event) {
    event.preventDefault();
    setError("");
    setEvents({});
    setRunning(true);
    try {
      const inspection = await generateInspection(
        { ...form, surfaceImage },
        (statusEvent) => setEvents((current) => ({
          ...current,
          [statusEvent.step]: statusEvent,
        })),
      );
      onComplete(inspection);
    } catch (submitError) {
      setError(submitError.message);
    } finally {
      setRunning(false);
    }
  }

  return (
    <main className="page-content">
      <section className="hero-section">
        <motion.div
          className="hero-copy"
          initial="hidden"
          animate="visible"
          variants={reveal}
        >
          <div className="eyebrow"><span className="eyebrow-line" /> ADVANCED MATERIALS / INSPECTION LAB</div>
          <h1>See beneath<br />the <span className="gradient-title">surface.</span></h1>
          <p>
            An experimental composite screening prototype, translating surface
            imagery into a model-estimated ultrasonic C-scan.
          </p>
          <div className="hero-note">
            <Sparkles size={16} />
            <span>ResNet18 <b>→</b> Transformer Encoder <b>→</b> CNN Generator</span>
          </div>
        </motion.div>

        <motion.div className="hero-visual" style={{ y: visualOffset }} aria-hidden="true">
          <div className="visual-orbit orbit-one" />
          <div className="visual-orbit orbit-two" />
          <div className="visual-plate">
            <div className="plate-layer layer-a" />
            <div className="plate-layer layer-b" />
            <div className="plate-layer layer-c" />
            <div className="plate-core"><ScanLine size={30} /></div>
            <div className="plate-crosshair" />
          </div>
          <div className="visual-coordinate coordinate-top">VISUAL SCHEMATIC / NOT MEASURED</div>
          <div className="visual-coordinate coordinate-bottom">LAMINATE STRUCTURE / CONCEPT</div>
          <div className="visual-signal signal-a" />
          <div className="visual-signal signal-b" />
        </motion.div>
      </section>

      <section className="feature-strip" aria-label="Model architecture">
        {[
          { icon: FileImage, title: "Surface input", detail: "Image normalization" },
          { icon: Layers3, title: "Latent encoding", detail: "Spatial attention" },
          { icon: Cpu, title: "Matrix synthesis", detail: "CNN-generated signal" },
        ].map((item, index) => (
          <motion.article
            className="feature-card"
            key={item.title}
            variants={reveal}
            initial="hidden"
            whileInView="visible"
            viewport={{ once: true, amount: 0.35 }}
            transition={{ delay: index * 0.08 }}
            whileHover={{ y: -4, borderColor: "rgba(54, 211, 235, .5)" }}
          >
            <span className="feature-icon"><item.icon size={18} /></span>
            <span><strong>{item.title}</strong><small>{item.detail}</small></span>
            <ArrowUpRight size={15} className="feature-arrow" />
          </motion.article>
        ))}
      </section>

      <section className="workspace-grid">
        <motion.section
          className="panel inspection-panel"
          initial="hidden"
          animate="visible"
          variants={reveal}
          transition={{ delay: 0.12 }}
        >
          <div className="panel-heading">
            <div>
              <div className="section-kicker">01 / NEW ANALYSIS</div>
              <h2>Inspection setup</h2>
            </div>
            <span className="panel-index">AEGIS · 01</span>
          </div>

          <div
            className={`upload-zone${isDragging ? " dragging" : ""}${preview ? " has-image" : ""}`}
            onDragEnter={(event) => {
              event.preventDefault();
              setIsDragging(true);
            }}
            onDragOver={(event) => event.preventDefault()}
            onDragLeave={(event) => {
              if (!event.currentTarget.contains(event.relatedTarget)) setIsDragging(false);
            }}
            onDrop={onDrop}
          >
            {preview ? (
              <>
                <img className="surface-preview" src={preview} alt="Selected composite surface preview" />
                <div className="upload-file-chip">
                  <FileImage size={15} />
                  <span>{surfaceImage.name}</span>
                  <button type="button" onClick={() => setSurfaceImage(null)} aria-label="Remove image">×</button>
                </div>
              </>
            ) : (
              <>
                <span className="upload-icon"><UploadCloud size={24} /></span>
                <strong>Drop a surface image here</strong>
                <span>or select a file from your device</span>
                <small>PNG, JPG, WEBP · Image is used for inference only</small>
              </>
            )}
            {!preview && <button className="button-secondary choose-file" type="button" onClick={() => fileInputRef.current?.click()}>Browse image</button>}
            <input
              ref={fileInputRef}
              id="surface-upload"
              className="file-input"
              type="file"
              accept="image/*"
              aria-label="Upload composite surface image"
              onChange={(event) => chooseFile(event.target.files?.[0])}
            />
          </div>

          <div className="metadata-warning">
            <AlertCircle size={16} />
            <span>Component values are recorded in the report. This checkpoint was trained with unknown metadata, so those values are not model inputs.</span>
          </div>

          <form onSubmit={submit} className="inspection-form">
            <div className="form-grid">
              <label>
                <span>Component ID <small>OPTIONAL</small></span>
                <input name="componentId" value={form.componentId} onChange={update} placeholder="e.g. PANEL-07" />
              </label>
              <label>
                <span>Material <small>OPTIONAL</small></span>
                <input name="material" value={form.material} onChange={update} placeholder="Leave blank if unknown" />
              </label>
              <label>
                <span>Thickness <small>MM · OPTIONAL</small></span>
                <input name="thicknessMm" type="number" min="0.001" step="0.001" value={form.thicknessMm} onChange={update} placeholder="Leave blank if unknown" />
              </label>
              <label>
                <span>Number of plies <small>OPTIONAL</small></span>
                <input name="plies" type="number" min="1" step="1" value={form.plies} onChange={update} placeholder="Leave blank if unknown" />
              </label>
              <label className="form-span-two">
                <span>Layup configuration <small>OPTIONAL</small></span>
                <input name="layup" value={form.layup} onChange={update} placeholder="Leave blank if unknown" />
              </label>
              <label className="form-span-two">
                <span>Inspection depth <small>MM · OPTIONAL</small></span>
                <input name="inspectionDepthMm" type="number" min="0.001" step="0.001" value={form.inspectionDepthMm} onChange={update} placeholder="Not supplied" />
              </label>
            </div>

            {error && <div className="inline-error"><AlertCircle size={16} /> {error}</div>}
            {inferenceReady === null && !healthError && (
              <div className="metadata-warning" role="status"><LoaderCircle className="spin" size={15} /> Checking whether a trained deployment checkpoint is available.</div>
            )}
            {inferenceReady === false && (
              <div className="metadata-warning" role="alert">
                <AlertCircle size={16} />
                <span>{healthError || "No trained deployment checkpoint is installed. Cross-validation fold checkpoints are exploratory and are not loaded automatically."}</span>
              </div>
            )}
            {inferenceReady === true && inferenceMode === "exploratory_demo" && (
              <div className="metadata-warning experimental-model-warning" role="alert">
                <AlertCircle size={16} />
                <span>Exploratory cross-validation checkpoint enabled for this demo. It did not reliably outperform the mean baseline and is not validated for inspections; entered material, thickness, layup, and ply values are not model inputs.</span>
              </div>
            )}
            <button className="button-primary generate-button" type="submit" disabled={running || !surfaceImage || inferenceReady !== true}>
              {running
                ? <><LoaderCircle className="spin" size={18} /> GENERATING ESTIMATE</>
                : inferenceReady === false
                  ? <><AlertCircle size={18} /> PREDICTION UNAVAILABLE</>
                  : inferenceReady === null
                    ? <><LoaderCircle className="spin" size={18} /> CHECKING MODEL</>
                    : inferenceMode === "exploratory_demo"
                      ? <><ScanLine size={18} /> RUN EXPLORATORY DEMO</>
                      : <><ScanLine size={18} /> GENERATE DAMAGE PREDICTION</>}
            </button>
          </form>

          <div className="workflow-footnote">
            <Check size={14} /> Outputs are saved with this inspection for later review.
          </div>
        </motion.section>

        <motion.aside
          className="panel pipeline-panel"
          initial="hidden"
          animate="visible"
          variants={reveal}
          transition={{ delay: 0.2 }}
        >
          <div className="panel-heading compact">
            <div>
              <div className="section-kicker">02 / LIVE WORKFLOW</div>
              <h2>Processing pipeline</h2>
            </div>
            <span className={`live-indicator${running ? " is-running" : ""}`}><i /> {running ? "RUNNING" : inferenceReady === false ? "MODEL OFFLINE" : inferenceReady === null ? "CHECKING" : inferenceMode === "exploratory_demo" ? "DEMO MODEL" : "READY"}</span>
          </div>
          <PipelineStatus events={events} running={running} />
          <div className="pipeline-legend">
            <span><i className="legend-complete" /> Confirmed</span>
            <span><i className="legend-pending" /> Awaiting result</span>
          </div>
          <div className="pipeline-caption">
            <span>Stages advance on backend events as each operation runs.</span>
            <span className="caption-code">RESEARCH PROTOTYPE · INPUT METADATA UNUSED</span>
          </div>
        </motion.aside>
      </section>

      <motion.section
        className="disclaimer-band"
        initial={{ opacity: 0 }}
        whileInView={{ opacity: 1 }}
        viewport={{ once: true }}
      >
        <div className="disclaimer-symbol">!</div>
        <div>
          <strong>Research estimate — not a certified inspection</strong>
          <p>Surface imagery does not fully determine internal damage. Validate any findings with appropriate non-destructive testing.</p>
        </div>
      </motion.section>
    </main>
  );
}
