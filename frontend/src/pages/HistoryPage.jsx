import React, { useCallback, useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  ArrowUpRight,
  Box,
  FileText,
  LoaderCircle,
  PackageOpen,
  RefreshCw,
  ScanLine,
} from "lucide-react";
import { listInspections, retryInspectionReport } from "../services/api";

function formatDate(value) {
  if (!value) return "Time not recorded";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export default function HistoryPage({ onNewInspection, onOpenInspection }) {
  const [inspections, setInspections] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [retrying, setRetrying] = useState("");

  const refresh = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const data = await listInspections();
      setInspections(data.inspections || []);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  async function retryReport(inspectionId) {
    setRetrying(inspectionId);
    setError("");
    try {
      await retryInspectionReport(inspectionId);
      await refresh();
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setRetrying("");
    }
  }

  return (
    <main className="page-content history-page">
      <motion.section className="page-heading" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}>
        <div>
          <div className="eyebrow"><span className="eyebrow-line" /> ARCHIVE / INSPECTION RECORDS</div>
          <h1>Inspection <span className="gradient-title">history.</span></h1>
          <p>Saved inputs, predictions, and reports are associated by inspection ID.</p>
        </div>
        <button className="button-primary" type="button" onClick={onNewInspection}><ScanLine size={17} /> New inspection</button>
      </motion.section>

      {error && <div className="inline-error"><AlertCircle size={16} /> {error}</div>}

      {loading ? (
        <div className="history-list" aria-label="Loading saved inspections" aria-busy="true">
          <div className="skeleton-card" />
          <div className="skeleton-card" />
        </div>
      ) : inspections.length === 0 ? (
        <section className="empty-history panel">
          <span className="empty-history-icon"><Box size={28} /></span>
          <h2>No inspections saved yet</h2>
          <p>Completed predictions and reports will appear here.</p>
          <button className="button-secondary" type="button" onClick={onNewInspection}>Start an inspection</button>
        </section>
      ) : (
        <section className="history-list" aria-label="Saved inspections">
          {inspections.map((inspection, index) => {
            const reportAvailable = inspection.report_status === "generated";
            const parameters = inspection.parameters || {};
            return (
              <motion.article
                className="history-card panel"
                key={inspection.inspection_id}
                initial={{ opacity: 0, y: 14 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: Math.min(index * 0.045, 0.28) }}
                whileHover={{ y: -3 }}
              >
                <button className="history-preview" type="button" onClick={() => onOpenInspection({
                  ...inspection,
                  surface: inspection.surface_url,
                  csv: inspection.csv_url,
                  cscan: inspection.cscan_url,
                  report: inspection.report_url,
                  package: inspection.package_url,
                  report_status: inspection.report_status,
                })}>
                  <img src={inspection.cscan_url} alt={`C-scan for ${inspection.component_id || inspection.inspection_id}`} />
                  <span><ScanLine size={14} /> OPEN RESULT <ArrowUpRight size={13} /></span>
                </button>
                <div className="history-details">
                  <div className="history-meta">
                    <span className={`report-status ${reportAvailable ? "available" : "unavailable"}`}>
                      <i /> {reportAvailable ? "PDF REPORT READY" : "REPORT NEEDS ATTENTION"}
                    </span>
                    <span className="history-date">{formatDate(inspection.created_at)}</span>
                  </div>
                  <h2>{inspection.component_id || "Unidentified component"}</h2>
                  <p className="inspection-id">INSPECTION {inspection.inspection_id}</p>
                  <div className="history-parameters">
                    <span>{parameters.material || "Material not provided"}</span>
                    <span>{parameters.thickness_mm ? `${parameters.thickness_mm} mm` : "Thickness unavailable"}</span>
                    <span>{parameters.plies ? `${parameters.plies} plies` : "Plies unavailable"}</span>
                  </div>
                  <div className="history-actions">
                    <button className="button-tertiary" type="button" onClick={() => onOpenInspection({
                      ...inspection,
                      surface: inspection.surface_url,
                      csv: inspection.csv_url,
                      cscan: inspection.cscan_url,
                      report: inspection.report_url,
                      package: inspection.package_url,
                    })}>
                      View details
                    </button>
                    {reportAvailable ? (
                      <>
                        <a className="button-tertiary" href={inspection.report_url}><FileText size={15} /> Download PDF</a>
                        <a className="button-tertiary" href={inspection.package_url}><PackageOpen size={15} /> ZIP package</a>
                      </>
                    ) : (
                      <button
                        className="button-tertiary"
                        type="button"
                        disabled={retrying === inspection.inspection_id}
                        onClick={() => retryReport(inspection.inspection_id)}
                      >
                        {retrying === inspection.inspection_id ? <LoaderCircle className="spin" size={15} /> : <RefreshCw size={15} />}
                        Retry PDF
                      </button>
                    )}
                  </div>
                </div>
              </motion.article>
            );
          })}
        </section>
      )}
    </main>
  );
}
