import { Activity, RefreshCw } from "lucide-react";
import type { HealthStatus, MetricsSnapshot } from "../types";

interface MetricsViewProps {
  health: HealthStatus | null;
  metrics: MetricsSnapshot | null;
  onRefresh: () => Promise<void>;
}

export function MetricsView({ health, metrics, onRefresh }: MetricsViewProps) {
  return (
    <div className="single-col">
      <div className="card">
        <div className="card-header">
          <h2>
            <Activity size={17} /> Runtime Telemetry, Tokens &amp; Cost
          </h2>
          <button type="button" className="btn-xs" onClick={() => onRefresh()}>
            <RefreshCw size={12} /> Refresh
          </button>
        </div>

        <div className="kpi-grid">
          <div className="kpi-box">
            <span className="kpi-label">API Status</span>
            <strong className="kpi-val">{health?.status?.toUpperCase() || "UNKNOWN"}</strong>
            <span className="muted mono">v{health?.version || "0.1.0"}</span>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">Process RSS</span>
            <strong className="kpi-val">
              {(metrics?.rss_mb ?? health?.rss_mb ?? 0).toFixed(1)} MB
            </strong>
            <span className="muted">FastAPI + LangGraph</span>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">LLM Requests</span>
            <strong className="kpi-val">{metrics?.llm_requests ?? 0}</strong>
            <span className="muted">Tracked calls</span>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">Estimated Cost</span>
            <strong className="kpi-val">
              ${Number(metrics?.total_estimated_usd ?? 0).toFixed(5)}
            </strong>
            <span className="muted mono">
              {metrics?.total_input_tokens ?? 0} in / {metrics?.total_output_tokens ?? 0} out
            </span>
          </div>
        </div>

        {metrics && (
          <details className="details-box" open>
            <summary>Raw /metrics snapshot</summary>
            <pre className="code-block">{JSON.stringify(metrics, null, 2)}</pre>
          </details>
        )}
      </div>
    </div>
  );
}
