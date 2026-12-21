import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  BookOpen,
  History,
  KeyRound,
  Lock,
  Map as MapIcon,
  Moon,
  Navigation,
  Sun,
  Sunset,
  Unlock,
} from "lucide-react";
import { api, getStoredApiKey, setStoredApiKey } from "./api";
import { AuditHistoryView } from "./components/AuditHistoryView";
import { MetricsView } from "./components/MetricsView";
import { MissionControlView } from "./components/MissionControlView";
import { SitesView } from "./components/SitesView";
import { SopRagView } from "./components/SopRagView";
import type {
  AuditEntry,
  AuditVerification,
  HealthStatus,
  MetricsSnapshot,
  MissionRecord,
  SitePreset,
} from "./types";

type ThemeMode = "light" | "dusk" | "dark";
type TabId = "mission" | "rag" | "sites" | "audit" | "metrics";

const THEME_CYCLE: ThemeMode[] = ["light", "dusk", "dark"];

export default function App() {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = localStorage.getItem("skycrew_theme");
    return saved === "dark" || saved === "dusk" ? saved : "light";
  });
  const [tab, setTab] = useState<TabId>("mission");
  const [apiKeyInput, setApiKeyInput] = useState(() => getStoredApiKey());
  const [authOk, setAuthOk] = useState(false);
  const [showKeyModal, setShowKeyModal] = useState(() => !getStoredApiKey());
  const [authError, setAuthError] = useState<string | null>(null);

  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [sites, setSites] = useState<SitePreset[]>([]);
  const [missions, setMissions] = useState<MissionRecord[]>([]);
  const [selectedMission, setSelectedMission] = useState<MissionRecord | null>(null);
  const [ledger, setLedger] = useState<AuditEntry[]>([]);
  const [verification, setVerification] = useState<AuditVerification | null>(null);
  const [metrics, setMetrics] = useState<MetricsSnapshot | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("skycrew_theme", theme);
  }, [theme]);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((cur) => (cur === msg ? null : cur));
    }, 2800);
  }, []);

  const refreshProtectedData = useCallback(async () => {
    const [siteList, missionList, ledgerList, auditCheck, metricsSnap] = await Promise.all([
      api.listSites(),
      api.listMissions(50),
      api.listAuditLedger(100),
      api.verifyAudit(),
      api.getMetrics(),
    ]);
    setSites(siteList);
    setMissions(missionList);
    setLedger(ledgerList);
    setVerification(auditCheck);
    setMetrics(metricsSnap);
    setAuthOk(true);
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const h = await api.getHealth();
      setHealth(h);
    } catch {
      setHealth(null);
    }
    if (!getStoredApiKey()) {
      setAuthOk(false);
      return;
    }
    try {
      await api.checkAuth();
      await refreshProtectedData();
      setShowKeyModal(false);
      setAuthError(null);
    } catch {
      setAuthOk(false);
      setShowKeyModal(true);
    }
  }, [refreshProtectedData]);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const handleSaveApiKey = async () => {
    setStoredApiKey(apiKeyInput);
    setAuthError(null);
    try {
      await api.checkAuth();
      await refreshProtectedData();
      setShowKeyModal(false);
      showToast("API key verified");
    } catch (err: unknown) {
      setAuthOk(false);
      setAuthError(err instanceof Error ? err.message : "Invalid X-API-Key");
    }
  };

  const handleMissionUpdated = useCallback(
    (updated: MissionRecord) => {
      setSelectedMission(updated);
      setMissions((prev) => {
        const idx = prev.findIndex((m) => m.mission_id === updated.mission_id);
        if (idx === -1) return [updated, ...prev];
        const copy = [...prev];
        copy[idx] = updated;
        return copy;
      });
      if (
        ["AWAITING_APPROVAL", "COMPLETED", "BLOCKED", "REJECTED_HITL", "FAILED"].includes(
          updated.status
        )
      ) {
        api.listAuditLedger(100).then(setLedger).catch(() => {});
        api.verifyAudit().then(setVerification).catch(() => {});
        api.getMetrics().then(setMetrics).catch(() => {});
      }
    },
    []
  );

  const activeSite = sites.find((s) => s.is_active) || sites[0] || null;

  const cycleTheme = () => {
    const idx = THEME_CYCLE.indexOf(theme);
    setTheme(THEME_CYCLE[(idx + 1) % THEME_CYCLE.length]);
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Navigation size={18} />
          </div>
          <div>
            <div className="brand-name">SkyCrew Mission Control</div>
            <div className="brand-sub">
              LangGraph · Pinecone SOP RAG · Gemini · PX4 SITL
            </div>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Primary">
          <button
            type="button"
            className={`nav-tab ${tab === "mission" ? "active" : ""}`}
            onClick={() => setTab("mission")}
          >
            <Navigation size={15} /> Mission Control
          </button>
          <button
            type="button"
            className={`nav-tab ${tab === "rag" ? "active" : ""}`}
            onClick={() => setTab("rag")}
          >
            <BookOpen size={15} /> SOP RAG
          </button>
          <button
            type="button"
            className={`nav-tab ${tab === "sites" ? "active" : ""}`}
            onClick={() => setTab("sites")}
          >
            <MapIcon size={15} /> Sites &amp; NFZ
          </button>
          <button
            type="button"
            className={`nav-tab ${tab === "audit" ? "active" : ""}`}
            onClick={() => setTab("audit")}
          >
            <History size={15} /> History &amp; Audit
          </button>
          <button
            type="button"
            className={`nav-tab ${tab === "metrics" ? "active" : ""}`}
            onClick={() => setTab("metrics")}
          >
            <Activity size={15} /> Metrics
          </button>
        </nav>

        <div className="topbar-right">
          {activeSite && (
            <span className="pill pill-neutral">{activeSite.name}</span>
          )}
          <button
            type="button"
            className={`pill btn-pill ${authOk ? "pill-ok" : "pill-warn"}`}
            onClick={() => setShowKeyModal(true)}
            title="Configure X-API-Key"
          >
            {authOk ? <Unlock size={13} /> : <Lock size={13} />}
            {authOk ? "API Unlocked" : "Set API Key"}
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={cycleTheme}
            title={`Theme: ${theme}`}
            aria-label="Cycle theme"
          >
            {theme === "light" ? (
              <Sun size={16} />
            ) : theme === "dusk" ? (
              <Sunset size={16} />
            ) : (
              <Moon size={16} />
            )}
          </button>
        </div>
      </header>

      <main className="main-content">
        {tab === "mission" && (
          <MissionControlView
            activeSite={activeSite}
            selectedMission={selectedMission}
            onMissionUpdated={handleMissionUpdated}
            onToast={showToast}
            onAuthError={() => setShowKeyModal(true)}
          />
        )}
        {tab === "rag" && <SopRagView onAuthError={() => setShowKeyModal(true)} />}
        {tab === "sites" && (
          <SitesView sites={sites} onRefresh={refreshProtectedData} onToast={showToast} />
        )}
        {tab === "audit" && (
          <AuditHistoryView
            missions={missions}
            ledger={ledger}
            verification={verification}
            onInspectMission={(m) => {
              setSelectedMission(m);
              setTab("mission");
            }}
            onRefresh={refreshProtectedData}
          />
        )}
        {tab === "metrics" && (
          <MetricsView health={health} metrics={metrics} onRefresh={refreshAll} />
        )}
      </main>

      {showKeyModal && (
        <div className="modal-backdrop">
          <div className="modal-card">
            <div className="card-header">
              <h2>
                <KeyRound size={17} /> Authenticate SkyCrew API
              </h2>
            </div>
            <p className="muted">
              Enter your <code>SKYCREW_API_KEY</code> (default for local Docker Compose:{" "}
              <code>skycrew-local-compose-key</code>). Stored only in browser{" "}
              <code>localStorage</code>.
            </p>
            <input
              type="password"
              className="input-text"
              value={apiKeyInput}
              onChange={(e) => setApiKeyInput(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleSaveApiKey()}
              placeholder="SKYCREW_API_KEY"
            />
            {authError && <div className="alert-error">{authError}</div>}
            <div className="btn-row">
              <button type="button" className="btn btn-primary" onClick={handleSaveApiKey}>
                Unlock Console
              </button>
              {authOk && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setShowKeyModal(false)}
                >
                  Close
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
