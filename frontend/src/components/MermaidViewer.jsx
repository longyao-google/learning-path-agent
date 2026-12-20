import React, { useEffect, useRef, useState } from "react";
import mermaid from "mermaid";
import { ZoomIn, ZoomOut, RotateCcw, Copy, Check } from "lucide-react";

mermaid.initialize({
  startOnLoad: false,
  theme: "base",
  themeVariables: {
    primaryColor: "#eef2ff",
    primaryBorderColor: "#6366f1",
    primaryTextColor: "#1e293b",
    lineColor: "#64748b",
    fontFamily: "Inter, system-ui, -apple-system, sans-serif",
  },
  flowchart: {
    curve: "basis",
    nodeSpacing: 45,
    rankSpacing: 60,
  },
});

export default function MermaidViewer({ chart }) {
  const [svg, setSvg] = useState("");
  const [error, setError] = useState("");
  const [scale, setScale] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [copied, setCopied] = useState(false);
  const dragging = useRef(false);
  const lastPos = useRef({ x: 0, y: 0 });

  useEffect(() => {
    let cancelled = false;
    if (!chart) {
      setSvg("");
      setError("");
      return;
    }
    const id = `mermaid-graph-${Date.now()}`;
    mermaid
      .render(id, chart)
      .then(({ svg: rendered }) => {
        if (!cancelled) {
          setSvg(rendered);
          setError("");
          setScale(1);
          setPan({ x: 0, y: 0 });
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err?.message || "Failed to render Mermaid diagram.");
          setSvg("");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [chart]);

  const handleCopy = async () => {
    if (!chart) return;
    await navigator.clipboard.writeText(chart);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const onPointerDown = (e) => {
    dragging.current = true;
    lastPos.current = { x: e.clientX, y: e.clientY };
  };

  const onPointerMove = (e) => {
    if (!dragging.current) return;
    const dx = e.clientX - lastPos.current.x;
    const dy = e.clientY - lastPos.current.y;
    lastPos.current = { x: e.clientX, y: e.clientY };
    setPan((prev) => ({ x: prev.x + dx, y: prev.y + dy }));
  };

  const onPointerUp = () => {
    dragging.current = false;
  };

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h2>Dependency Graph</h2>
          <p className="muted">
            Drag to pan, use buttons to zoom.{" "}
            <span className="legend-dot critical" /> Critical path{" "}
            <span className="legend-dot done" /> Completed{" "}
            <span className="legend-dot normal" /> Flexible
          </p>
        </div>
        <div className="toolbar">
          <button
            className="icon-btn"
            onClick={() => setScale((s) => Math.max(0.4, +(s - 0.15).toFixed(2)))}
            title="Zoom out"
          >
            <ZoomOut size={16} />
          </button>
          <span className="zoom-label">{Math.round(scale * 100)}%</span>
          <button
            className="icon-btn"
            onClick={() => setScale((s) => Math.min(2.5, +(s + 0.15).toFixed(2)))}
            title="Zoom in"
          >
            <ZoomIn size={16} />
          </button>
          <button
            className="icon-btn"
            onClick={() => {
              setScale(1);
              setPan({ x: 0, y: 0 });
            }}
            title="Reset view"
          >
            <RotateCcw size={16} />
          </button>
          <button className="icon-btn" onClick={handleCopy} title="Copy Mermaid code">
            {copied ? <Check size={16} /> : <Copy size={16} />}
          </button>
        </div>
      </div>

      {error ? (
        <div className="banner error">{error}</div>
      ) : svg ? (
        <div
          className="mermaid-viewport"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerLeave={onPointerUp}
        >
          <div
            className="mermaid-canvas"
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${scale})`,
            }}
            dangerouslySetInnerHTML={{ __html: svg }}
          />
        </div>
      ) : (
        <div className="empty-state">Analyze a learning plan to visualize its dependency graph.</div>
      )}
    </div>
  );
}
