import React from "react";

export default function TimelineGantt({ timeline }) {
  if (!timeline || !timeline.periods || timeline.periods.length === 0) {
    return (
      <div className="card">
        <h2>Learning Timeline</h2>
        <div className="empty-state">No remaining modules to schedule.</div>
      </div>
    );
  }

  const budget = timeline.hours_per_period || 1;

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h2>Learning Timeline</h2>
          <p className="muted">
            {timeline.total_periods} {timeline.period_label}
            {timeline.total_periods === 1 ? "" : "s"} at {timeline.hours_per_period}h/
            {timeline.period_label}
          </p>
        </div>
      </div>

      <div className="gantt-list">
        {timeline.periods.map((period) => (
          <div key={period.period} className="gantt-row">
            <div className="gantt-label">
              <strong>{period.label}</strong>
              <span className="muted">{period.hours_scheduled}h</span>
            </div>
            <div className="gantt-track">
              {period.items.map((item, idx) => {
                const widthPct = Math.max(8, (item.hours / budget) * 100);
                return (
                  <div
                    key={`${period.period}-${item.id}-${idx}`}
                    className={`gantt-bar ${item.on_critical_path ? "critical" : "normal"}`}
                    style={{ width: `${widthPct}%` }}
                    title={`${item.title} — ${item.hours}h${item.on_critical_path ? " (Critical path)" : ""}${item.completed ? " ✓ completes module" : ""}`}
                  >
                    <span className="bar-title">{item.title}</span>
                    <span className="bar-hours">
                      {item.hours}h{item.completed ? " ✓" : ""}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
