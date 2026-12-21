import { History, RefreshCw, ShieldCheck, ShieldX } from "lucide-react";
import type { AuditEntry, AuditVerification, MissionRecord } from "../types";

interface AuditHistoryViewProps {
  missions: MissionRecord[];
  ledger: AuditEntry[];
  verification: AuditVerification | null;
  onInspectMission: (mission: MissionRecord) => void;
  onRefresh: () => Promise<void>;
}

export function AuditHistoryView({
  missions,
  ledger,
  verification,
  onInspectMission,
  onRefresh,
}: AuditHistoryViewProps) {
  return (
    <div className="mission-grid">
      <div className="card">
        <div className="card-header">
          <h2>
            <History size={17} /> Mission History (SQLite)
          </h2>
          <button type="button" className="btn-xs" onClick={() => onRefresh()}>
            <RefreshCw size={12} /> Refresh
          </button>
        </div>

        {missions.length === 0 ? (
          <p className="muted">No missions recorded yet. Launch one from Mission Control.</p>
        ) : (
          <div className="history-list">
            {missions.map((m) => (
              <button
                key={m.mission_id}
                type="button"
                className="history-row"
                onClick={() => onInspectMission(m)}
              >
                <div className="history-row-top">
                  <span className="mono">{m.mission_id}</span>
                  <span className={`status-badge status-${m.status.toLowerCase()}`}>
                    {m.status}
                  </span>
                </div>
                <div className="history-instruction">{m.instruction}</div>
                <div className="muted mono">
                  {m.site_id || "px4_sitl_yard"} · {new Date(m.created_at).toLocaleString()}
                </div>
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-header">
          <h2>Tamper-Evident SHA-256 Audit Ledger</h2>
          {verification && (
            <span className={`pill ${verification.valid ? "pill-ok" : "pill-danger"}`}>
              {verification.valid ? <ShieldCheck size={13} /> : <ShieldX size={13} />}{" "}
              {verification.valid
                ? `CHAIN VALID (${verification.checked_entries} entries)`
                : `BROKEN AT #${verification.broken_seq}`}
            </span>
          )}
        </div>

        {verification && (
          <div className="hash-head mono">
            Head hash: {verification.head_hash}
          </div>
        )}

        <div className="ledger-list">
          {ledger.map((entry) => (
            <div key={entry.seq} className="ledger-row">
              <div className="ledger-top">
                <span className="mono">
                  #{entry.seq} · {entry.event_type}
                </span>
                <span className="muted mono">{entry.actor}</span>
              </div>
              {entry.mission_id && (
                <div className="muted mono">mission: {entry.mission_id}</div>
              )}
              <div className="hash-mini mono">sha256: {entry.entry_hash.slice(0, 24)}...</div>
            </div>
          ))}
          {ledger.length === 0 && <p className="muted">Audit ledger is empty.</p>}
        </div>
      </div>
    </div>
  );
}
