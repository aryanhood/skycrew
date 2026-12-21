import { useEffect, useState, type ChangeEvent } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  ExternalLink,
  ImagePlus,
  Play,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  XCircle,
} from "lucide-react";
import { api } from "../api";
import type { MissionRecord, PlanCheckResponse, SitePreset } from "../types";
import { AirspaceMap } from "./AirspaceMap";

interface MissionControlViewProps {
  activeSite: SitePreset | null;
  selectedMission: MissionRecord | null;
  onMissionUpdated: (mission: MissionRecord) => void;
  onToast: (msg: string) => void;
  onAuthError: () => void;
}

const PIPELINE_STEPS = ["PLANNING", "SAFETY", "HITL", "EXECUTING", "PERCEPTION", "TERMINAL"];

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Failed to read image file."));
    reader.readAsDataURL(file);
  });
}

function downloadBlob(filename: string, content: string, mime = "application/json") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function resolveStageIndex(mission: MissionRecord | null, dryRun: PlanCheckResponse | null): number {
  if (mission) {
    const st = mission.status;
    if (st === "PLANNING") return 0;
    if (st === "AWAITING_APPROVAL") return 2;
    if (st === "EXECUTING" || st === "REJECTING") return 3;
    if (
      st === "COMPLETED" ||
      st === "BLOCKED" ||
      st === "REJECTED_HITL" ||
      st === "FAILED"
    ) {
      return 5;
    }
    return 1;
  }
  if (dryRun) return 1;
  return -1;
}

export function MissionControlView({
  activeSite,
  selectedMission,
  onMissionUpdated,
  onToast,
  onAuthError,
}: MissionControlViewProps) {
  const [instruction, setInstruction] = useState(
    "Fly a 1-waypoint inspection 30m north at 35m altitude and return home."
  );
  const [minBatteryRth, setMinBatteryRth] = useState("");
  const [imageName, setImageName] = useState("");
  const [imageBase64, setImageBase64] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dryRun, setDryRun] = useState<PlanCheckResponse | null>(null);
  const [liveMission, setLiveMission] = useState<MissionRecord | null>(selectedMission);

  useEffect(() => {
    setLiveMission(selectedMission);
    if (selectedMission) {
      setDryRun(null);
    }
  }, [selectedMission]);

  useEffect(() => {
    if (activeSite?.sample_instructions?.length) {
      setInstruction(activeSite.sample_instructions[0]);
    }
  }, [activeSite?.site_id]);

  // Poll active non-terminal missions automatically
  useEffect(() => {
    if (!liveMission) return;
    const activeStatuses = new Set(["PLANNING", "EXECUTING", "REJECTING"]);
    if (!activeStatuses.has(liveMission.status)) return;

    const timer = window.setInterval(async () => {
      try {
        const updated = await api.getMission(liveMission.mission_id);
        setLiveMission(updated);
        onMissionUpdated(updated);
      } catch {
        // ignore transient poll hiccup
      }
    }, 1000);

    return () => window.clearInterval(timer);
  }, [liveMission?.mission_id, liveMission?.status, onMissionUpdated]);

  const handleImagePick = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) {
      setImageName("");
      setImageBase64(null);
      return;
    }
    try {
      const b64 = await fileToBase64(file);
      setImageName(file.name);
      setImageBase64(b64);
    } catch (err) {
      setError(String(err));
    }
  };

  const handleDryRun = async () => {
    if (!instruction.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.planAndCheck({
        instruction: instruction.trim(),
        site_id: activeSite?.site_id,
      });
      setDryRun(res);
      setLiveMission(null);
      onToast(`Plan checked (${res.safety.risk_level})`);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.toLowerCase().includes("x-api-key")) onAuthError();
      setError(msg);
    } finally {
      setBusy(false);
    }
  };

  const handleLaunchMission = async () => {
    if (!instruction.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const parsedRth = minBatteryRth.trim() ? Number(minBatteryRth) : undefined;
      const started = await api.startMission({
        instruction: instruction.trim(),
        site_id: activeSite?.site_id,
        image_base64: imageBase64 ?? undefined,
        min_battery_rth: parsedRth && !Number.isNaN(parsedRth) ? parsedRth : undefined,
      });
      setDryRun(null);
      const initial = await api.getMission(started.mission_id);
      setLiveMission(initial);
      onMissionUpdated(initial);
      onToast(`Mission ${started.mission_id} launched`);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.toLowerCase().includes("x-api-key")) onAuthError();
      setError(msg);
    } finally {
      setBusy(false);
    }
  };

  const handleDecision = async (approved: boolean) => {
    if (!liveMission) return;
    setBusy(true);
    setError(null);
    try {
      await api.decideMission(liveMission.mission_id, approved);
      const updated = await api.getMission(liveMission.mission_id);
      setLiveMission(updated);
      onMissionUpdated(updated);
      onToast(approved ? "Approved — executing PX4 flight" : "Mission rejected before arming");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleExport = async (fmt: "qgc" | "wpl" | "geojson" | "ros2") => {
    if (!liveMission) return;
    try {
      const data = await api.exportMission(liveMission.mission_id, fmt);
      const extMap = {
        qgc: "plan",
        wpl: "waypoints",
        geojson: "geojson",
        ros2: "ros2.json",
      };
      const text = typeof data === "string" ? data : JSON.stringify(data, null, 2);
      downloadBlob(
        `${liveMission.mission_id}.${extMap[fmt]}`,
        text,
        fmt === "wpl" ? "text/plain" : "application/json"
      );
      onToast(`Exported ${liveMission.mission_id}.${extMap[fmt]}`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const activePlan = liveMission?.plan ?? dryRun?.plan ?? null;
  const activeSafety = liveMission?.safety ?? dryRun?.safety ?? null;
  const activeTools = liveMission?.planner_tools ?? dryRun?.planner_tools ?? null;
  const stageIndex = resolveStageIndex(liveMission, dryRun);

  return (
    <div className="mission-grid">
      {/* Left column: Map + Pipeline */}
      <div className="panel-stack">
        <div className="card">
          <div className="card-header">
            <h2>Spatial Airspace &amp; Route</h2>
            {liveMission && (
              <span className={`status-badge status-${liveMission.status.toLowerCase()}`}>
                {liveMission.status}
              </span>
            )}
          </div>
          <AirspaceMap
            airspace={activeSite?.airspace ?? null}
            waypoints={activePlan?.waypoints ?? []}
            safety={activeSafety}
          />

          {/* Pipeline Stepper */}
          <div className="stepper">
            {PIPELINE_STEPS.map((label, idx) => {
              const state =
                stageIndex < 0
                  ? "idle"
                  : idx < stageIndex
                    ? "done"
                    : idx === stageIndex
                      ? "active"
                      : "idle";
              return (
                <div key={label} className={`step step-${state}`}>
                  <span className="step-dot" />
                  <span>{label}</span>
                </div>
              );
            })}
          </div>
        </div>

        {/* HITL Approval Card */}
        {liveMission?.status === "AWAITING_APPROVAL" && (
          <div className="card card-hitl">
            <div className="card-header">
              <h2 className="hitl-title">
                <AlertTriangle size={18} /> Human-in-the-Loop Approval Required
              </h2>
              <span className="pill pill-warn">PX4 NOT ARMED</span>
            </div>
            <p className="muted">
              Deterministic safety flagged this flight as <strong>HIGH RISK</strong>. PX4 is paused at
              LangGraph <code>interrupt()</code> and will not arm without explicit authorization.
            </p>
            {activeSafety?.high_risk_reasons?.length ? (
              <ul className="reason-list">
                {activeSafety.high_risk_reasons.map((r) => (
                  <li key={r}>{r}</li>
                ))}
              </ul>
            ) : null}
            <div className="btn-row">
              <button
                type="button"
                className="btn btn-primary"
                disabled={busy}
                onClick={() => handleDecision(true)}
              >
                <CheckCircle2 size={16} /> Approve &amp; Fly PX4
              </button>
              <button
                type="button"
                className="btn btn-danger"
                disabled={busy}
                onClick={() => handleDecision(false)}
              >
                <XCircle size={16} /> Reject &amp; Abort
              </button>
            </div>
          </div>
        )}

        {/* Deterministic Safety Checks */}
        {activeSafety && (
          <div className="card">
            <div className="card-header">
              <h2>
                {activeSafety.approved_to_fly ? (
                  <ShieldCheck size={17} />
                ) : (
                  <ShieldAlert size={17} />
                )}{" "}
                Deterministic Python Safety Gate
              </h2>
              <span
                className={`pill ${
                  activeSafety.risk_level === "BLOCKED"
                    ? "pill-danger"
                    : activeSafety.risk_level === "HIGH"
                      ? "pill-warn"
                      : "pill-ok"
                }`}
              >
                {activeSafety.risk_level}
              </span>
            </div>
            <div className="checks-list">
              {activeSafety.checks.map((chk, idx) => (
                <div
                  key={`${chk.rule}-${idx}`}
                  className={`check-row ${chk.passed ? "check-pass" : "check-fail"}`}
                >
                  <span className="mono">{chk.rule}</span>
                  <span className="check-detail">{chk.detail}</span>
                  <span
                    className={`pill ${
                      chk.severity === "BLOCK"
                        ? "pill-danger"
                        : chk.severity === "HIGH_RISK"
                          ? "pill-warn"
                          : "pill-ok"
                    }`}
                  >
                    {chk.passed ? "PASS" : chk.severity}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Right column: Copilot composer & mission telemetry/exports */}
      <div className="panel-stack">
        <div className="card">
          <div className="card-header">
            <h2>
              <Sparkles size={17} /> Mission Copilot
            </h2>
            <span className="muted mono">{activeSite?.site_id || "px4_sitl_yard"}</span>
          </div>

          <label className="field-label" htmlFor="mission-instruction">
            Plain-English Mission Instruction
          </label>
          <textarea
            id="mission-instruction"
            rows={3}
            className="input-textarea"
            value={instruction}
            onChange={(e) => setInstruction(e.target.value)}
            placeholder="Describe waypoints, altitude, and inspection task..."
          />

          {activeSite?.sample_instructions?.length ? (
            <div className="chip-row">
              {activeSite.sample_instructions.map((sample) => (
                <button
                  key={sample}
                  type="button"
                  className="chip"
                  onClick={() => setInstruction(sample)}
                >
                  {sample.length > 52 ? `${sample.slice(0, 52)}...` : sample}
                </button>
              ))}
            </div>
          ) : null}

          <div className="form-split">
            <div>
              <label className="field-label" htmlFor="rth-floor">
                Auto-RTH Battery Floor % (optional)
              </label>
              <input
                id="rth-floor"
                type="number"
                min={5}
                max={95}
                placeholder="Default (30%)"
                className="input-text"
                value={minBatteryRth}
                onChange={(e) => setMinBatteryRth(e.target.value)}
              />
            </div>

            <div>
              <label className="field-label" htmlFor="vlm-frame">
                Aerial Frame for VLM Perception (optional)
              </label>
              <label className="file-picker" htmlFor="vlm-frame">
                <ImagePlus size={15} />
                <span>{imageName || "Attach PNG / JPG frame"}</span>
                <input
                  id="vlm-frame"
                  type="file"
                  accept="image/png,image/jpeg"
                  onChange={handleImagePick}
                  hidden
                />
              </label>
            </div>
          </div>

          {error && <div className="alert-error">{error}</div>}

          <div className="btn-row">
            <button
              type="button"
              className="btn btn-secondary"
              disabled={busy}
              onClick={handleDryRun}
            >
              Dry Run (Plan &amp; Check)
            </button>
            <button
              type="button"
              className="btn btn-primary"
              disabled={busy}
              onClick={handleLaunchMission}
            >
              <Play size={15} /> Launch Live Flight (PX4)
            </button>
          </div>
        </div>

        {/* Mission Plan & Citations */}
        {activePlan && (
          <div className="card">
            <div className="card-header">
              <h2>Planner Proposal &amp; SOP Citations</h2>
              <span className="mono muted">{activePlan.mission_id}</span>
            </div>
            <p className="rationale">{activePlan.rationale || "No rationale provided."}</p>
            {activePlan.sop_citations.length > 0 && (
              <div className="chip-row">
                {activePlan.sop_citations.map((c) => (
                  <span key={c} className="pill pill-accent mono">
                    {c}
                  </span>
                ))}
              </div>
            )}
            {activeTools && activeTools.length > 0 && (
              <details className="details-box">
                <summary>Planner tool calls ({activeTools.length})</summary>
                <pre className="code-block">{JSON.stringify(activeTools, null, 2)}</pre>
              </details>
            )}
          </div>
        )}

        {/* Exports, Flight Log, VLM Perception, LangSmith */}
        {liveMission && (
          <div className="card">
            <div className="card-header">
              <h2>Mission Execution, VLM &amp; Exports</h2>
              {liveMission.langsmith_trace_url && (
                <a
                  href={liveMission.langsmith_trace_url}
                  target="_blank"
                  rel="noreferrer"
                  className="trace-link"
                >
                  LangSmith Trace <ExternalLink size={13} />
                </a>
              )}
            </div>

            {liveMission.error && <div className="alert-error">{liveMission.error}</div>}

            {liveMission.plan?.waypoints?.length ? (
              <div className="export-bar">
                <span className="muted">Export mission:</span>
                <button type="button" className="btn-xs" onClick={() => handleExport("qgc")}>
                  <Download size={12} /> QGC .plan
                </button>
                <button type="button" className="btn-xs" onClick={() => handleExport("wpl")}>
                  <Download size={12} /> MAVLink .waypoints
                </button>
                <button type="button" className="btn-xs" onClick={() => handleExport("geojson")}>
                  <Download size={12} /> GeoJSON
                </button>
                <button type="button" className="btn-xs" onClick={() => handleExport("ros2")}>
                  <Download size={12} /> ROS 2 Path
                </button>
              </div>
            ) : null}

            {liveMission.perception && (
              <div className="subpanel">
                <h3>Perception VLM Inspection</h3>
                <p>{liveMission.perception.summary}</p>
                <div className="chip-row">
                  <span className="pill pill-neutral">
                    Severity: {liveMission.perception.severity}
                  </span>
                  <span className="pill pill-neutral">
                    Confidence: {(liveMission.perception.confidence * 100).toFixed(0)}%
                  </span>
                  <span className="pill pill-accent">
                    Action: {liveMission.perception.recommended_action}
                  </span>
                </div>
              </div>
            )}

            {liveMission.flight_log && (
              <details className="details-box" open>
                <summary>
                  PX4 Flight Log ({liveMission.flight_log.events?.length ?? 0} events
                  {liveMission.flight_log.rth_triggered ? " · Auto-RTH" : ""})
                </summary>
                <pre className="code-block">
                  {JSON.stringify(liveMission.flight_log, null, 2)}
                </pre>
              </details>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
