import React, { useState } from "react";
import { Loader2, Sparkles, CheckCircle2, Circle } from "lucide-react";
import MermaidViewer from "./components/MermaidViewer.jsx";
import TimelineGantt from "./components/TimelineGantt.jsx";

const SAMPLE_PLAN = `# Engineering Onboarding Plan

- Dev Environment Setup (2h) — no prerequisites
- Git & Code Review (2h) — requires Dev Environment Setup
- Backend Architecture (6h) — requires Dev Environment Setup
- Observability & Alerts (3h) — requires Dev Environment Setup
- Integration Testing (3h) — requires Git & Code Review and Backend Architecture
- Production Deployment (2h) — requires Integration Testing and Observability & Alerts`;

export default function App() {
  const [planText, setPlanText] = useState(SAMPLE_PLAN);
  const [hoursPerPeriod, setHoursPerPeriod] = useState(3);
  const [periodLabel, setPeriodLabel] = useState("day");
  const [modules, setModules] = useState([]);
  const [completedIds, setCompletedIds] = useState([]);
  const [analysis, setAnalysis] = useState(null);
  const [timeline, setTimeline] = useState(null);
  const [mermaid, setMermaid] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const applyBundle = (data) => {
    setModules(data.modules || []);
    setAnalysis(data.analysis || null);
    setTimeline(data.timeline || null);
    setMermaid(data.mermaid || "");
  };

  const handleAnalyze = async () => {
    setLoading(true);
    setError("");
    setCompletedIds([]);
    try {
      const res = await fetch("/api/analyze-plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          plan_text: planText,
          hours_per_period: Number(hoursPerPeriod),
          period_label: periodLabel,
          completed_ids: [],
        }),
      });
      if (!res.ok) throw new Error(`API error (${res.status})`);
      const data = await res.json();
      if (data.status === "no_modules") {
        setError(
          data.assistant_summary || "No actionable learning modules were extracted."
        );
        return;
      }
      applyBundle(data);
    } catch (err) {
      setError(err?.message || "Failed to analyze learning plan.");
    } finally {
      setLoading(false);
    }
  };

  const triggerReplan = async (nextModules, nextHours, nextLabel, nextCompleted) => {
    if (!nextModules.length) return;
    try {
      const res = await fetch("/api/replan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          modules: nextModules,
          hours_per_period: Number(nextHours),
          period_label: nextLabel,
          completed_ids: nextCompleted,
        }),
      });
      if (!res.ok) return;
      const data = await res.json();
      applyBundle(data);
    } catch {
      // Keep previous visual state if transient error occurs
    }
  };

  const toggleCompleted = (id) => {
    const next = completedIds.includes(id)
      ? completedIds.filter((c) => c !== id)
      : [...completedIds, id];
    setCompletedIds(next);
    triggerReplan(modules, hoursPerPeriod, periodLabel, next);
  };

  const handleHoursChange = (val) => {
    const num = Math.max(0.5, Number(val) || 0.5);
    setHoursPerPeriod(num);
    triggerReplan(modules, num, periodLabel, completedIds);
  };

  const handlePeriodChange = (val) => {
    setPeriodLabel(val);
    triggerReplan(modules, hoursPerPeriod, val, completedIds);
  };

  const ok = analysis?.status === "ok";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1>Learning Path Agent</h1>
          <p>Paste a Markdown learning or onboarding plan to visualize dependencies &amp; optimize your schedule.</p>
        </div>
        <span className="badge">ADK + Mermaid UI</span>
      </header>

      <div className="layout">
        <aside className="sidebar">
          <div className="card">
            <div className="card-header" style={{ marginBottom: 8 }}>
              <h2>Learning Plan (Markdown)</h2>
              <button className="btn-link" onClick={() => setPlanText(SAMPLE_PLAN)}>
                Load sample
              </button>
            </div>
            <textarea
              value={planText}
              onChange={(e) => setPlanText(e.target.value)}
              placeholder="Paste your Markdown learning or onboarding plan..."
            />

            <div className="row">
              <div className="field">
                <label htmlFor="hours">Hours per {periodLabel}</label>
                <input
                  id="hours"
                  type="number"
                  min="0.5"
                  step="0.5"
                  value={hoursPerPeriod}
                  onChange={(e) => handleHoursChange(e.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="period">Period unit</label>
                <select
                  id="period"
                  value={periodLabel}
                  onChange={(e) => handlePeriodChange(e.target.value)}
                >
                  <option value="day">Day</option>
                  <option value="week">Week</option>
                </select>
              </div>
            </div>

            <button className="btn-primary" onClick={handleAnalyze} disabled={loading || !planText.trim()}>
              {loading ? (
                <>
                  <Loader2 size={16} className="spin" /> Analyzing with agent...
                </>
              ) : (
                <>
                  <Sparkles size={16} /> Analyze Plan
                </>
              )}
            </button>
          </div>

          {modules.length > 0 && (
            <div className="card">
              <h2>Modules ({completedIds.length}/{modules.length} done)</h2>
              <p className="muted" style={{ marginBottom: 10 }}>
                Toggle completed modules to instantly recalculate the graph and timeline.
              </p>
              <div className="module-list">
                {modules.map((m) => {
                  const done = completedIds.includes(m.id);
                  return (
                    <div
                      key={m.id}
                      className={`module-item ${done ? "done" : ""}`}
                      onClick={() => toggleCompleted(m.id)}
                    >
                      {done ? (
                        <CheckCircle2 size={17} color="#188038" style={{ flexShrink: 0, marginTop: 2 }} />
                      ) : (
                        <Circle size={17} color="#94a3b8" style={{ flexShrink: 0, marginTop: 2 }} />
                      )}
                      <div>
                        <div className="module-title">
                          <strong>{m.title}</strong>
                        </div>
                        <div className="module-meta">
                          {m.duration_hours != null ? `${m.duration_hours}h` : "duration missing"}
                          {m.depends_on?.length ? ` · req: ${m.depends_on.join(", ")}` : " · no prereqs"}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </aside>

        <main className="main-panel">
          {error && <div className="banner error">{error}</div>}

          {analysis?.status === "error" && (
            <div className="banner error">
              <strong>{analysis.error_type}:</strong>{" "}
              {analysis.message || JSON.stringify(analysis.missing || analysis.details)}
            </div>
          )}

          {analysis?.status === "needs_clarification" && (
            <div className="banner warning">
              <strong>Missing durations:</strong>{" "}
              {analysis.missing_durations.map((m) => m.title).join(", ")}. Please add duration estimates in your plan and re-analyze.
            </div>
          )}

          {ok && (
            <div className="kpi-grid">
              <div className="kpi">
                <div className="kpi-label">Total Effort</div>
                <div className="kpi-value">{analysis.total_effort_hours}h</div>
              </div>
              <div className="kpi">
                <div className="kpi-label">Critical Path</div>
                <div className="kpi-value">{analysis.critical_path_hours}h</div>
              </div>
              <div className="kpi">
                <div className="kpi-label">Scheduled Duration</div>
                <div className="kpi-value">
                  {timeline ? `${timeline.total_periods} ${periodLabel}${timeline.total_periods === 1 ? "" : "s"}` : "—"}
                </div>
              </div>
              <div className="kpi">
                <div className="kpi-label">Parallel Waves</div>
                <div className="kpi-value">{analysis.parallel_waves?.length ?? 0}</div>
              </div>
            </div>
          )}

          <MermaidViewer chart={mermaid} />
          {ok && <TimelineGantt timeline={timeline} />}
        </main>
      </div>
    </div>
  );
}
