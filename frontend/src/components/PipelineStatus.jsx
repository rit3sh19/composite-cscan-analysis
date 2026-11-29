import React from "react";
import {
  Check,
  Cpu,
  Database,
  FileImage,
  FileText,
  Layers3,
  ScanLine,
  Sparkles,
} from "lucide-react";

const steps = [
  ["upload", "Surface image", FileImage],
  ["preprocessing", "Image validation", ScanLine],
  ["image_preprocessing", "Resize & normalize", ScanLine],
  ["feature_extraction", "ResNet18 features", Cpu],
  ["transformer_encoding", "Transformer encoder", Layers3],
  ["latent_representation", "Latent representation", Sparkles],
  ["cnn_generation", "CNN Generator", Cpu],
  ["csv_generated", "Synthetic CSV", Database],
  ["cscan_generated", "C-scan generation", ScanLine],
  ["report_generation", "PDF report", FileText],
];

export default function PipelineStatus({ events = {}, running = false }) {
  return (
    <div className="pipeline-status" aria-live="polite">
      {running && Object.keys(events).length === 0 && (
        <div className="indeterminate-status">
          <span className="indeterminate-track"><i /></span>
          <span>Starting the inspection workflow…</span>
        </div>
      )}
      <div className="pipeline-list">
        {steps.map(([key, label, Icon], index) => {
          const event = events[key];
          const status = event?.status || "pending";
          return (
            <div className={`status-step ${status}`} key={key}>
              <span className="pipeline-connector" aria-hidden="true" />
              <span className="status-icon">
                {status === "complete" ? <Check size={14} /> : <Icon size={14} />}
              </span>
              <span className="status-label">{label}</span>
              <span className="status-index">{String(index + 1).padStart(2, "0")}</span>
              {event?.error && <small className="status-error">{event.error}</small>}
            </div>
          );
        })}
      </div>
    </div>
  );
}
