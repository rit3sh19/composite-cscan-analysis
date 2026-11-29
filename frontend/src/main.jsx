import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { AnimatePresence, motion, MotionConfig } from "framer-motion";
import { Accessibility, Activity, History, ScanLine } from "lucide-react";
import UploadPage from "./pages/UploadPage";
import ResultPage from "./pages/ResultPage";
import HistoryPage from "./pages/HistoryPage";
import "./styles.css";

function App() {
  const [page, setPage] = useState("inspection");
  const [result, setResult] = useState(null);
  const [animationsEnabled, setAnimationsEnabled] = useState(
    () => window.localStorage.getItem("composite-animations") !== "off",
  );

  useEffect(() => {
    window.localStorage.setItem("composite-animations", animationsEnabled ? "on" : "off");
  }, [animationsEnabled]);

  function startInspection() {
    setResult(null);
    setPage("inspection");
  }

  return (
    <MotionConfig reducedMotion={animationsEnabled ? "user" : "always"}>
      <div className={`app-shell${animationsEnabled ? "" : " motion-disabled"}`}>
        <header className="topbar">
          <a className="brand-lockup" href="/" onClick={(event) => {
            event.preventDefault();
            startInspection();
          }}>
            <span className="brand-mark"><ScanLine size={21} /></span>
            <span>
              <strong>AEGIS / COMPOSITES</strong>
              <small>NON-DESTRUCTIVE RESEARCH SYSTEM</small>
            </span>
          </a>
          <nav className="top-navigation" aria-label="Primary navigation">
            <button
              type="button"
              className={page === "inspection" || page === "result" ? "nav-button selected" : "nav-button"}
              onClick={startInspection}
            >
              <Activity size={16} /> New inspection
            </button>
            <button
              type="button"
              className={page === "history" ? "nav-button selected" : "nav-button"}
              onClick={() => setPage("history")}
            >
              <History size={16} /> Inspection history
            </button>
            <button
              type="button"
              className="motion-toggle"
              onClick={() => setAnimationsEnabled((enabled) => !enabled)}
              aria-pressed={!animationsEnabled}
              title={animationsEnabled ? "Disable animations" : "Enable animations"}
            >
              <Accessibility size={17} />
              <span>{animationsEnabled ? "Motion on" : "Motion off"}</span>
            </button>
          </nav>
        </header>
        <AnimatePresence mode="wait" initial={false}>
          <motion.div
            className="page-transition"
            key={page}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.28, ease: "easeOut" }}
          >
            {page === "inspection" && (
              <UploadPage
                onComplete={(inspection) => {
                  setResult(inspection);
                  setPage("result");
                }}
              />
            )}
            {page === "result" && result && (
              <ResultPage
                result={result}
                onReset={startInspection}
                onOpenHistory={() => setPage("history")}
              />
            )}
            {page === "history" && (
              <HistoryPage
                onNewInspection={startInspection}
                onOpenInspection={(inspection) => {
                  setResult(inspection);
                  setPage("result");
                }}
              />
            )}
          </motion.div>
        </AnimatePresence>
        <footer className="app-footer">
          <span>RESEARCH PROTOTYPE · NOT A CERTIFIED NDT SYSTEM</span>
          <span>MODEL OUTPUTS ARE ESTIMATES</span>
        </footer>
      </div>
    </MotionConfig>
  );
}

createRoot(document.getElementById("root")).render(<App />);
